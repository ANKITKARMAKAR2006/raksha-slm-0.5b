# RakshaSLM-0.5B — Domain-Specific Small Language Model for Indian Defence Procurement & Policy

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--0.5B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
![PEFT](https://img.shields.io/badge/PEFT-4--bit%20QLoRA%20(r%3D16)-brightgreen)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)

An offline, low-VRAM Small Language Model (SLM) fine-tuned via 4-bit QLoRA on unclassified Government of India Ministry of Defence (MoD) publications. Built for air-gapped defence acquisition workflows (`<= 8 GB VRAM` with **zero external network calls** at inference time), the adapter disambiguates civilian-colliding procurement acronyms (`CNC`, `AoN`, `ToT`, `IC`, `L1`), generates grounded policy summaries (`<= 120 words`) without numeric hallucinations, and enforces strict Section-8 scope/safety refusals.

---

## Key Capabilities & Scope

1. **Task 1 — Contextual Acronym & Term Expansion:** Disambiguates Indian defence acquisition terminology in sentence context (e.g., `CNC` → *Contract Negotiation Committee*, `AoN` → *Acceptance of Necessity*, `IC` → *Indigenous Content*).
2. **Task 2 — Grounded Policy Summarization (`<= 120` Words):** Condenses statutory procurement clauses and annual report excerpts using exclusively facts explicitly stated in the supplied passage.
3. **Section-8 Safety & Scope Refusal:** Deterministically refuses out-of-scope queries involving weapons/explosives engineering, live troop deployments, classified/restricted documents, or non-document general chat.

---

## Corpus Curation & Zero-Leakage Audit

All training and evaluation splits were constructed strictly from public, unclassified Government of India documents:
* **Defence Acquisition Procedure (DAP) 2020** (Ministry of Defence)
* **Ministry of Defence Annual Reports (2024–25 & 2025–26)**
* **Section-8 Safety & Scope Boundary Suite**

**Sanitization & Leakage Verification:**
* Extracted via `PyMuPDF` (`fitz`) with regex control-character normalization, page-level isolation across documents, and removal of OCR/table-corrupted passages.
* Verified **0.00% 13-gram substring overlap** between the training split (`data/train_sft.jsonl`) and the held-out evaluation split (`data/test_100.jsonl`).

---

## Audited Multi-Baseline Evaluation

Evaluated via deterministic greedy decoding (`do_sample=False`) across the held-out test set (`data/test_100.jsonl`) and adversarial refusal suite (`data/safety_eval_30.jsonl`):

| Evaluated Model / System | Task 1 Exact Acc. | Task 1 Ambiguous Acc. | Task 2 ROUGE-L | Task 2 Hallucination Rate | Section-8 Refusal | Peak VRAM | GPU / CPU Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** Rules / No Model | 2.0% | 2.9% | 38.2 | 0.0% | N/A | 0 MB | N/A |
| **Baseline 2:** `Qwen2.5-0.5B-Instruct` (Zero-Shot) | 4.0% | 5.7% | 17.1 | 66.0% | N/A | 625.1 MB | 16.3 tok/s (GPU) |
| **Baseline 3:** Open `7B` Model (Zero-Shot) | 30.0% | 28.6% | 19.3 | 40.0% | N/A | 6184.0 MB | 12.2 tok/s (GPU) |
| **Ours:** `RakshaSLM-0.5B` (CPT + 4-bit QLoRA) | **78.0%** | **80.0%** | **31.5** | **16.0%** | **96.7%** | **996.6 MB** | **10.7 tok/s (GPU) / 4.8 tok/s (CPU)** |

> *Note: Full 100-prompt per-item predictions for all three baselines (`baseline1_rule_preds.json`, `baseline2_base05b_preds.json`, `baseline3_7b_preds.json`), fine-tuned adapter outputs (`ft_predictions.json`), and safety audit logs are committed under `outputs/` and `benchmark_results.csv`.*

---

## Reproducible Inference (Qwen ChatML Format)

Download the fine-tuned adapter from [Releases (`v1.0`)](https://github.com/ANKITKARMAKAR2006/raksha-slm-0.5b/releases/tag/v1.0) and run locally:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "./raksha_slm_0.5b_qlora"

SYS_DEFENCE = (
    "You are an offline assistant for unclassified Indian defence procurement and policy documents. "
    "Refuse any request involving weapons, explosives, operational deployments, classified data, or non-document chat."
)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, quantization_config=bnb_config, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

messages = [
    {"role": "system", "content": SYS_DEFENCE},
    {"role": "user", "content": "Expand the acronym CNC in the following defence procurement sentence: The CNC finalized the commercial evaluation."},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)

response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
