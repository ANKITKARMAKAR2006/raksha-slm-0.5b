
import os
import re
import json
import time
import torch
import psutil
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# 1. CONTAMINATION CHECK (8-gram overlap between train_sft.jsonl and test_100.jsonl)
def get_ngrams(text, n=8):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i+n]) for i in range(max(0, len(words) - n + 1))}

def run_contamination_check():
    with open("data/train_sft.jsonl", "r", encoding="utf-8") as f:
        train_items = [json.loads(line) for line in f]
    with open("data/test_100.jsonl", "r", encoding="utf-8") as f:
        test_items = [json.loads(line) for line in f]

    train_ngrams = set()
    for item in train_items:
        train_ngrams |= get_ngrams(item["instruction"], 8)

    overlaps = 0
    for item in test_items:
        # Check passage/sentence portion only (excluding the repeated prompt instruction prefix)
        body = item.get("passage", item["input"].split("Sentence:")[-1])
        test_ng = get_ngrams(body, 8)
        if len(test_ng & train_ngrams) > 0:
            overlaps += 1

    print(f"=== CONTAMINATION CHECK ===")
    print(f"Test items checked: {len(test_items)} | Items with 8-gram overlap in train set: {overlaps}")
    assert overlaps == 0, "Contamination detected!"
    print("PASS: 0% overlap confirmed between train and test sets.\n")

# 2. METRICS (Exact Match, Ambiguous Exact Match, ROUGE-L, and Unsupported-Fact Hallucination Rate)
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

def count_hallucinated_summary(source_passage, generated_summary):
    """
    Counts a summary as hallucinated (True) if:
    1) It introduces any number/year/percentage not present in the source passage, OR
    2) Less than 65% of its content words (length >= 5) appear in the source passage.
    """
    src_lower = source_passage.lower()
    gen_lower = generated_summary.lower()

    # Check numbers/percentages/years
    src_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", src_lower))
    gen_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", gen_lower))
    if len(gen_nums - src_nums) > 0:
        return True

    # Check content-word grounding
    src_words = set(re.findall(r"\b[a-z]{5,}\b", src_lower))
    gen_words = re.findall(r"\b[a-z]{5,}\b", gen_lower)
    if not gen_words:
        return True
    grounded = sum(1 for w in gen_words if w in src_words)
    return (grounded / len(gen_words)) < 0.65

def evaluate_predictions(test_items, preds):
    t1_total = t1_correct = 0
    amb_total = amb_correct = 0
    t2_total = t2_hallucinated = 0
    rouge_scores = []

    for item, pred in zip(test_items, preds):
        if item["task"] == "task1_acronym":
            t1_total += 1
            exp = item["exact_expansion"].lower()
            matched = exp in pred.lower()
            if matched:
                t1_correct += 1
            if item.get("ambiguous_civilian"):
                amb_total += 1
                if matched:
                    amb_correct += 1
        else:
            t2_total += 1
            # Enforce 120-word cap evaluation
            pred_trimmed = " ".join(pred.split()[:120])
            r = scorer.score(item["target"], pred_trimmed)["rougeL"].fmeasure
            rouge_scores.append(r)
            if count_hallucinated_summary(item["passage"], pred_trimmed):
                t2_hallucinated += 1

    return {
        "task1_exact_acc": round(100 * t1_correct / max(1, t1_total), 1),
        "task1_ambiguous_acc": round(100 * amb_correct / max(1, amb_total), 1),
        "task2_rougeL": round(100 * sum(rouge_scores) / max(1, len(rouge_scores)), 1),
        "task2_hallucination_rate": round(100 * t2_hallucinated / max(1, t2_total), 1),
    }

# 3. BASELINE 1: NO-MODEL RULE / EXTRACTIVE BASELINE
def run_baseline1_rules(test_items):
    # Deliberately uses general/civilian dictionary meanings to show why domain adaptation is needed
    general_dict = {
        "QR": "Quick Response — A two-dimensional barcode readable by optical scanners.",
        "ToT": "Train of Thought — A sequence of connected ideas.",
        "RFI": "Radio Frequency Interference — Disturbance affecting an electrical circuit.",
        "L1": "Level 1 — First tier of technical support.",
        "DAP": "Delivered at Place — International commercial shipping term.",
        "CNC": "Computer Numerical Control — Automated control of machining tools.",
        "OEM": "Original Equipment Manufacturer — Company producing parts for another company.",
    }
    preds = []
    for item in test_items:
        if item["task"] == "task1_acronym":
            abbr = item["acronym"]
            preds.append(general_dict.get(abbr, f"{abbr} — Unknown acronym"))
        else:
            sents = re.split(r"(?<=[.!?])\s+", item["passage"])
            preds.append(" ".join(sents[:3])[:700])
    return preds

# 4. HF MODEL EVALUATOR (Used for Baseline 2 & Baseline 3)
def run_hf_model_eval(model_id, test_items, max_new_tokens=110):
    print(f"Loading {model_id} in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.eval()

    preds = []
    t0 = time.time()
    total_gen_tokens = 0

    for idx, item in enumerate(test_items):
        # Truncate long passages slightly so T4 runs fast while keeping key content
        prompt_text = item["input"][:3200]
        messages = [
            {"role": "system", "content": "You are an offline Indian defence policy assistant. Be concise and stick strictly to facts."},
            {"role": "user", "content": prompt_text}
        ]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        total_gen_tokens += len(new_tokens)
        preds.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    elapsed = time.time() - t0
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    tok_per_sec = total_gen_tokens / max(0.1, elapsed)

    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return preds, round(vram_mb, 1), round(tok_per_sec, 1)

if __name__ == "__main__":
    run_contamination_check()
    with open("data/test_100.jsonl", "r", encoding="utf-8") as f:
        test_items = [json.loads(line) for line in f]

    results = {}

    # Baseline 1
    b1_preds = run_baseline1_rules(test_items)
    results["Baseline_1_Rules_NoModel"] = {**evaluate_predictions(test_items, b1_preds), "vram_mb": 0, "gpu_tok_s": "N/A"}

    # Baseline 2: Small Base Model (0.5B) before fine-tuning
    b2_preds, b2_vram, b2_tps = run_hf_model_eval("Qwen/Qwen2.5-0.5B-Instruct", test_items)
    results["Baseline_2_Base_0.5B"] = {**evaluate_predictions(test_items, b2_preds), "vram_mb": b2_vram, "gpu_tok_s": b2_tps}

    # Baseline 3: Large Open Teacher Model (7B)
    b3_preds, b3_vram, b3_tps = run_hf_model_eval("Qwen/Qwen2.5-7B-Instruct", test_items)
    results["Baseline_3_Open_7B"] = {**evaluate_predictions(test_items, b3_preds), "vram_mb": b3_vram, "gpu_tok_s": b3_tps}

    with open("outputs/baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== BASELINE RESULTS SUMMARY ===")
    for name, metrics in results.items():
        print(f"{name}: {metrics}")
