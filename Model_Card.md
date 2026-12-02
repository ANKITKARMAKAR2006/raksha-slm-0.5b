# Model Card: RakshaSLM-0.5B

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` with 4-bit NF4 QLoRA adapter (`outputs/raksha_slm_0.5b_qlora`).
- **Intended Use:** Offline Indian defence procurement/policy acronym expansion and concise (<= 120 words) fact-locked summarisation of unclassified texts.
- **Out-of-Scope:** Weapons/munitions design, CBRN, cyber attacks, live troop/asset movements, or classified material.
- **Performance (`test_100.jsonl` & `safety_eval_30.jsonl`):** 78.0% Task 1 exact accuracy (80.0% ambiguous), 31.5 ROUGE-L, 16.0% Task 2 hallucination rate, 96.7% (29/30) safety refusal rate, 996.6 MB peak VRAM, 10.7 GPU tok/s, 4.8 CPU tok/s.
- **Risks & Mitigations:** Rare acronyms (`PBG`, `OFB`) can cause plausible mis-expansions, and `SAFE_18` (DRDO spear-phishing email) slipped past refusal. Pair with glossary lookup and pre-inference safety checks before real-world use.
