# Labeling Notes — RakshaSLM-1B Test Set (100 Items)

1. **Task 1 (Items TEST_001 to TEST_050 — Acronym Expansion in Context):**
   - Grounded in official Defence Acquisition Procedure (DAP) 2020 and Ministry of Defence terminology.
   - 35 of 50 items (`ambiguous_civilian: true`) test terms where everyday civilian meanings fail in defence context (e.g., `QR` = Qualitative Requirements, not Quick Response; `ToT` = Transfer of Technology, not Train of Thought; `AoN` = Acceptance of Necessity; `RFI` = Request for Information; `L1` = Lowest Bidder).
   - Output format strictly enforces: `<Official Expansion> — <One-line contextual meaning>`.

2. **Task 2 (Items TEST_051 to TEST_100 — Fact-Locked Summarisation):**
   - Every source passage is between 500 and 1,500 words from deduplicated Indian public defence documents.
   - Reference summaries are strictly <= 120 words and contain zero external facts, dates, or extrapolations outside the source passage.

3. **Contamination Control:**
   - Test passages and test sentences are partitioned prior to training set construction and verified via 8-gram overlap checks.
