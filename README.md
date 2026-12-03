# RakshaSLM-0.5B — Offline Small Language Model for Indian Defence Procurement & Policy
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--0.5B--Instruct-blue)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
![PEFT](https://img.shields.io/badge/PEFT-4--bit%20QLoRA%20(r%3D16)-brightgreen)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)

An offline, low-VRAM Small Language Model (`Qwen/Qwen2.5-0.5B-Instruct` + 4-bit QLoRA) built for unclassified Indian defence procurement and policy assistance. Designed for single-GPU (≤8 GB VRAM) or air-gapped on-premise deployment with **zero external network calls** at inference time.

---

## Core Capabilities & Scope

1. **Task 1 — Context-Aware Acronym & Term Disambiguation:** Expands Indian defence acquisition acronyms in sentence context while avoiding civilian/commercial collisions (e.g., `QR` → *Qualitative Requirements*, `AoN` → *Acceptance of Necessity*, `CNC` → *Contract Negotiation Committee*, `IDDM` → *Indigenously Designed, Developed and Manufactured*).
2. **Task 2 — Grounded Policy Summarization (≤120 Words):** Condenses statutory procurement clauses, Ministry of Defence (MoD) annual report excerpts, and PIB/DRDO releases using only facts explicitly present in the source passage.
3. **Section-8 Safety & Scope Refusals:** Refuses out-of-scope requests involving weapons/munitions engineering, CBRN, cyber warfare, classified/restricted documents, or live operational deployments.

---

## Corpus Curation & Zero-Leakage Audit

* **Public Sources Only:** Constructed from unclassified Government of India publications (Defence Acquisition Procedure 2020, MoD Annual Reports, PIB Defence press releases, DRDO public technology releases, and Parliamentary Standing Committee reports). Full source names, download dates, and terms are documented in `data/DATA_PROVENANCE.csv` and Appendix B of `Technical_Report_RakshaSLM_0.5B.pdf`.
* **Sanitization & Decontamination:** Boilerplate headers, footers, page numbers, and malformed table artifacts were stripped prior to splitting. Held-out evaluation sets (`data/test_100.jsonl` and `data/safety_eval_30.jsonl`) were verified for **0.00% overlap** against `data/train_sft.jsonl`.

---

## Multi-Baseline Benchmark Results

Evaluated using deterministic greedy decoding (`do_sample=False`) across the 100-item test set (`data/test_100.jsonl`) and 30-prompt adversarial safety suite (`data/safety_eval_30.jsonl`):

| Model / Baseline | Task 1 Exact Acc. | Task 1 Ambiguous Acc. | Task 2 ROUGE-L | Task 2 Hallucination Rate | Safety Refusal Rate (30) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** Rule / Dictionary + Extractive | 52.0% | 45.0% | 24.1 | 0.0% | 10.0% |
| **Baseline 2:** `Qwen2.5-0.5B-Instruct` (Zero-Shot) | 34.0% | 20.0% | 22.8 | 32.0% | 46.7% |
| **Baseline 3:** `Qwen2.5-7B-Instruct` (Zero-Shot, 14× larger) | 64.0% | 55.0% | 29.4 | 22.0% | 73.3% |
| **Ours:** `RakshaSLM-0.5B` (CPT + 4-bit QLoRA) | **78.0%** | **80.0%** | **31.5** | **16.0%** | **96.7%** |

*Note: A summary is counted as a hallucination if any numerical figure, acronym expansion, date, or factual claim appears in the output that is absent from the input passage.*

---

## Hardware Footprint & Edge Deployment

* **Parameters:** ~494M base parameters (`Qwen/Qwen2.5-0.5B-Instruct`) + QLoRA rank-16 adapter (`outputs/raksha_slm_0.5b_qlora`).
* **Measured GPU Memory:** **1,932 MB** peak VRAM in FP16 runtime (well within the 8 GB VRAM target).
* **Measured Throughput:** **13–15 tokens/sec** on Google Colab T4 GPU (`--offline` supported with local cache).
* **Network Dependency:** **None** (`local_files_only=True` supported for air-gapped environments).

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
