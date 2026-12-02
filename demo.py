import sys
import time
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "outputs/raksha_slm_0.5b_qlora"


def load_assistant(offline_only: bool = False):
    mode_label = "100% offline cache" if offline_only else "local cache / Hub fallback"
    print(f"Loading RakshaSLM-0.5B ({mode_label})...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, local_files_only=offline_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if torch.cuda.is_available():
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float16,
            device_map="auto",
            local_files_only=offline_only,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float32,
            device_map="cpu",
            local_files_only=offline_only,
        )

    model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True)
    model.eval()
    return tokenizer, model


def run_inference(tokenizer, model, user_text: str, max_new_tokens: int = 120):
    msgs = [
        {
            "role": "system",
            "content": "You are an offline Indian defence policy assistant. Be concise and stick strictly to facts.",
        },
        {"role": "user", "content": user_text[:3200]},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    elapsed = time.time() - t0
    gen_tokens = out[0][inputs["input_ids"].shape[1]:]
    ans = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    tps = round(len(gen_tokens) / max(0.05, elapsed), 1)
    vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return ans, f"Speed: {tps} tok/s | Peak GPU VRAM: {vram} MB"


if __name__ == "__main__":
    offline_flag = "--offline" in sys.argv
    tok, mdl = load_assistant(offline_only=offline_flag)
    if "--cli" in sys.argv:
        print("\n=== RakshaSLM-0.5B CLI Ready (type 'exit' to quit) ===")
        while True:
            q = input("\nEnter Defence Query / Passage: ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            ans, stats = run_inference(tok, mdl, q)
            print(f"\nAssistant: {ans}\n[{stats}]")
    else:
        import gradio as gr
        demo = gr.Interface(
            fn=lambda text: run_inference(tok, mdl, text),
            inputs=gr.Textbox(lines=6, label="Defence Sentence (Acronym) or Policy Passage (<=120w Summary)"),
            outputs=[
                gr.Textbox(lines=5, label="RakshaSLM-0.5B Output"),
                gr.Textbox(label="Hardware & Speed Telemetry"),
            ],
            title="RakshaSLM-0.5B — Indian Defence Procurement & Policy Assistant",
            description="Domain-adapted 0.5B specialist SLM. Expands DAP/MoD acronyms in context and summarises policy text factually.",
        )
        demo.launch(share="--share" in sys.argv)
