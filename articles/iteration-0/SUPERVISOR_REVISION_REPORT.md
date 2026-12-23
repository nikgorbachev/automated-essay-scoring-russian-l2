# Thesis-to-Article Revision Report (`iteration-0`)

**Prepared for:** Prof. Mikhail Kopotev (and thesis supervision team)  
**Scope:** Complete mapping of bug fixes, methodological upgrades, and new empirical results moving from the defended M.Sc. thesis (*Automated Essay Scoring for L2 Russian*, 2026) and the initial `main.tex` draft to the updated Overleaf manuscript (`articles/iteration-0/main.tex`).

---

## Executive Summary

Before submitting the article draft for peer review, we conducted a full end-to-end audit of the preprocessing pipeline, cross-validation splits, feature extraction, neural training loops, hybrid fusion scripts, confusion-matrix plotting, and bibliography. While the core scientific narrative of the thesis held up cleanly, the audit caught **one critical post-hoc plotting/calibration bug**, **two major sources of evaluation leakage**, **confounded fusion settings**, and **several factual/citation discrepancies** in the earlier `main.tex` draft.

All issues have now been fixed in a unified, unit-tested codebase (`59` verified models on `N = 1,092` clean essays from `238` learners across `414` exam sittings). The headline outcomes are substantially stronger and reviewer-proof:

- **Zero-leakage unseen-student scoring:** Best single model reaches **QWK = 0.817** (`XLM-R + Calibrated CORAL`); best overall system (**Late Fusion of Calibrated XLM-R + Russian monolingual ruBERT**) reaches **QWK = 0.832 ± 0.009** ($p = 0.0010$ vs. single model), **95.2% within $\pm 1$ ACTFL sublevel**, only **2 catastrophic errors ($|\text{err}| \ge 3$)** out of 1,092 essays, **0 Novice$\leftrightarrow$Advanced errors**, and **Exam-Sitting Holistic QWK = 0.845** (**84.5%** three-band accuracy across 414 exams).
- **Root cause of the thesis's bimodal confusion matrix solved:** We diagnosed and fixed the **Frozen-Threshold Pitfall** in Transformer-CORAL, rescuing `0.5`-threshold decoding from bimodal collapse (`QWK 0.443 → 0.814`) and raising verified 3-band accuracy from the thesis's broken `61.4%` to **80.6% per essay** and **84.5% per exam sitting**.
- **Voice preserved:** The updated Overleaf draft keeps the original title, Introduction ("Intermediate Plateau" framing), Related Work, and Discussion structure while replacing every erroneous table/figure/citation with programmatically verified outputs.

---

## Step-by-Step Changelog: Thesis & Early Draft → Updated Article

### 1. Dataset Hygiene & Leak-Free Splits

| # | Thesis / Early Draft Location | Issue Identified | Fix Applied & Verified Impact |
|---|---|---|---|
| **1.1** | Thesis Ch. 3 (`N = 1,138`); `01_preprocessing` | Raw folder ingestion pulled in **84 `/TO STANDARDIZE/` near-duplicate copies** (median similarity `0.961`) and **6 `/Heritage students/` duplicates** of essays already in `/Original_Writing/`, causing cross-fold near-duplicate leakage and inflating rare tails (`NM 21→36`, `AH 12→19`). | Retained strictly original submissions; fixed 12 previously dropped score formatting variants (e.g., `1+`, `1.9 +`, `2.0.`); decoded 7 UTF-16 LE files cleanly; stripped 25,109 XML transcription markup tags while preserving authentic learner Russian spelling/grammar; flagged 14 `<10`-word stubs (`is_stub`). Final clean cohort: **`N = 1,092` essays, `238` students, `414` exam sittings**. |
| **1.2** | Thesis Ch. 5 & Ch. 7 (`StratifiedKFold`, essay-level) | Most learners wrote 3–4 prompts per exam sitting (sharing 1 holistic ACTFL score), and 10 learners appeared in 2 years. Essay-level `StratifiedKFold` leaked learner identity across train/test splits, inflating QWK by `~+0.05`. | Switched to **5-fold nested `StratifiedGroupKFold` grouped strictly by `Student_ID` across all years** (zero student overlap verified programmatically). Added an **inner group-stratified dev split** (`~16.7%` of outer train) for all tuning, early stopping, and fusion weight selection; outer test folds remain completely untouched. |
| **1.3** | Thesis Ch. 3 & Ch. 7 (label slips, e.g., p. 82) | Occasional slips referred to Label `0` as "Novice Low", Label `7` as "Superior", or coarse bands as `0–2 / 3–5 / 6–7`. | Enforced exact ACTFL labels everywhere (`0 = Novice Mid` … `7 = Advanced High`; true 3-band split: Novice `{0,1}`, Intermediate `{2,3,4}`, Advanced `{5,6,7}`). |

---

### 2. Critical Bug Fix: Confusion Matrix Collapse & the Frozen-Threshold Pitfall

| # | Thesis / Early Draft Location | Issue Identified | Fix Applied & Verified Impact |
|---|---|---|---|
| **2.1** | **Thesis Fig. 7.7 (p. 80), Fig. 7.8 (p. 82), Table 7.7, Sec. 7.7.2**; Early `main.tex` line 125 (`61%`) | Figure 7.7 showed severe bimodal collapse into Classes `0` and `7` (actual recomputed metrics: **Acc = 14.0%, QWK = 0.638, MAE = 1.614** — contradicting the 5-fold CV table's `54.7%` Acc / `0.868` QWK). Figure 7.8 and Table 7.7's `61.4%` coarse accuracy were computed directly from that broken matrix. | **Root cause diagnosed (Frozen-Threshold Pitfall):** Under standard uniform Transformer fine-tuning (`lr = 1e-5`, ~540 steps), zero-initialized CORAL biases stayed trapped near `0` (`|b_k| ≤ 0.0028`), collapsing all 7 thresholds onto the origin (`Fig. 2a`) so `0.5`-threshold decoding split essays bimodally into Classes `0` and `7` (`QWK = 0.443`, `MAE = 2.556`). **Fixed via two-part calibration:** (1) empirical `inner_train` log-odds bias initialization (Laplace $\epsilon = 0.5$) + (2) 4-group differential `AdamW` LR (`backbone = 1e-5`, `head_w = 2e-4`, `head_b = 5e-3`, zero weight decay on biases). |
| **2.2** | Article **Table 5, Table 6, Fig. 2(a), Fig. 3** | Needed programmatic guarantee that plotted confusion matrices match logged CV metrics. | Added `verify_state_dict_roundtrip()` + `assert_cm_matches_metrics()` across all 59 models. Calibration expanded learned thresholds to `[-4.17..+5.05]` (XLM-R) and `[-4.43..+5.29]` (ruBERT), lifted `0.5`-threshold decoding by **`+0.37` QWK** (`0.443 → 0.814`), made calibrated CORAL #1 single-model QWK on both backbones (`0.817` XLM-R, `0.812` ruBERT), enabled calibrated `ruBERT + CORN` to reach the lowest single-model MAE (`0.538`), and raised verified 3-band accuracy to **80.6% per essay** and **84.5% per exam** (`Fig. 3`). |

---

### 3. Missing Baselines, Length Confounding & Unconfounded Fusion

| # | Thesis / Early Draft Location | Issue Identified | Fix Applied & Verified Impact |
|---|---|---|---|
| **3.1** | Thesis Ch. 4.2.1 vs. Ch. 5 (Length Confounding) | Feature models excluded raw length while XLM-R implicitly saw sequence length up to 512 tokens, leaving RQ1 open to a "word-counter" critique. Also, 512-token truncation rate was unreported. | Added **Length-Only Ridge** (`QWK = 0.563 ± 0.035`), **Feature-24 + Length** (`QWK = 0.772 ± 0.014`), and a **512-token truncation audit** (`Fig. 1b`): Feature-24 beats length alone by **`+0.192` QWK ($p < 0.0001$)**, and calibrated XLM-R beats Feature-24+Length by **`+0.045` QWK ($p < 0.0001$)**. |
| **3.2** | Thesis Ch. 5 & Ch. 7 (Missing Baselines) | Only `xlm-roberta-base` and linear feature models were benchmarked; no Russian monolingual Transformer, no TF-IDF, no GBDT, no statistical significance tests. | Added **Russian monolingual `DeepPavlov/rubert-base-cased`** (× 4 heads, halving `>512`-token truncation from `6.4%` → `3.1%` and `33.3%` → `8.3%` at Level 7), **Word+Char TF-IDF** (`0.749`), **LightGBM Regressor & Ordinal** (`0.731 / 0.722`), **2-layer MLP** tabular CORAL/CORN, and **10,000-resample student-cluster paired bootstrap tests** (`Table 4`). |
| **3.3** | Thesis Ch. 6 & Ch. 7 (`06_fusion/` notebooks, Table 7.6) | Early Fusion used `reduction='sum'` BCE instead of batch-mean `CoralLoss()`; Late Fusion re-trained Deep CORAL at `lr=2e-5` with `reduction='sum'` and tuned $\alpha$ on the evaluation fold. | Re-implemented unconfounded Early Fusion (matched batch-mean loss, `Dropout(0.1)`, `inner_train`-only scaling) and zero-retraining Late Fusion tuning $\alpha$ strictly on `inner_dev`. Confirmed feature fusion adds no gain over standalone Transformers ($p > 0.53$), whereas **Cross-Backbone Late Fusion (Calibrated XLM-R + ruBERT)** delivers a statistically significant gain on both QWK (**`0.832 ± 0.009`**, $+0.0152$, $p = 0.0010$) and MAE (**`0.546`**, $-0.0311$, $p = 0.0076$), reaching **Exam QWK = `0.845`**. |

---

### 4. Factual, Structural & Citation Fixes in `articles/iteration-0/main.tex`

| # | Early `main.tex` / Thesis Location | Issue Identified | Fix Applied |
|---|---|---|---|
| **4.1** | Early `main.tex` Table 1 (lines 71–89); Thesis Tables 7.2, 7.4, 7.6, Fig. 7.6 | Early `main.tex` Table 1 had 3 unexecuted rows (`Feature-19 CORAL/CORN`, `Feature-24 CE`) and 4 misreported rows (flipping `MSE > CE`); thesis Tables 7.2/7.4/7.6 had minor RMSE/Dummy transpositions. | Ran the full symmetric 19 / 24 / 24+Length matrix and auto-generated all LaTeX tables directly from verified `results/metrics/*.json` (zero manual typing). |
| **4.2** | Early `main.tex` lines 56, 59, 92, 113, 118, 120 | Leftover `WHAT ELSE???` placeholder, typo `scarsity`, unexecuted claim of a "two-layer MLP before the ordinal output" on Deep CORAL, unexecuted `{1e-5, 2e-5, 3e-5}` / `{8, 16}` grid claims, inaccurate fusion/decoding prose. | Removed all placeholders and aligned every architectural and experimental claim 1-to-1 with verified executed code. |
| **4.3** | Early `main.tex` bibliography & Thesis Bib `[13]`, `[18]`, `[21]` | CORAL & CORN both misattributed to NeurIPS 2020 (CORN entry hallucinated); `firoozi2023` was a prose note; `kopotev2025colloc` listed Vol. `9(2)` instead of `29(2)`; LanguageTool credited to Eric Nyberg instead of Daniel Naber; ARI credited to Kolak instead of Senter & Smith (1967). | Created verified `articles/iteration-0/references.bib` (27/27 entries live-checked: CORAL *PRL* 2020, CORN *Pattern Analysis and Applications* 26(3):941–955, Kopotev et al. 2025 *IJB* **29(2)**, Misgna et al. 2025 *AIR*, Wang et al. 2022 *NAACL*, Rozovskaya & Roth 2019 *TACL*, Naber 2003, Senter & Smith 1967). |
| **4.4** | Paper format & compliance | Single-column draft with zero figures, inverted Method/Results/Setup order, and no Ethics/Privacy statement. | Formatted as two-column ACL/BEA-ready manuscript with 6 tables, 5 vector figures, logical Method → Setup → Results → Error Analysis → Discussion (including Two-Track Evaluator/Tutor) → Conclusion → Limitations → Ethics & Data Privacy sections. |

---

## Compact Results Snapshot (Leak-Free 5-Fold Nested Group CV, `N = 1,092`)

| Model | Essay QWK (5-fold) | Essay MAE | 3-Band Acc | Exam QWK (`N=414`) | Exam 3-Band Acc |
|---|---:|---:|---:|---:|---:|
| Length-Only Ridge | `0.563 ± 0.035` | `0.807` | `72.2%` | `0.586` | `75.4%` |
| TF-IDF Word+Char Ridge | `0.749 ± 0.019` | `0.598` | `78.3%` | `0.771` | — |
| Feature-24 Ridge (MSE) | `0.755 ± 0.015` | `0.627` | `75.9%` | `0.787` | `80.0%` |
| Feature-24+Len Ridge | `0.772 ± 0.014` | `0.598` | `78.0%` | `0.801` | — |
| XLM-R + Softmax (CE) | `0.809 ± 0.018` | `0.547` | `81.7%` | `0.832` | `84.3%` |
| XLM-R + CORAL (Naive → **Cal.**) | `0.808` → **`0.817`** | `0.606` → `0.577` | `79.7%` | `0.834` | `82.9%` |
| ruBERT + CORN (Naive → **Cal.**) | `0.773` → `0.806` | `0.572` → **`0.538`** | **`81.7%`** | `0.824` | — |
| ruBERT + CORAL (Naive → **Cal.**) | `0.801` → **`0.812`** | `0.583` → `0.567` | `79.7%` | `0.835` | `82.9%` |
| **Late Fusion (XLM-R + ruBERT Cal.)** | **`0.832 ± 0.009`** | `0.546` | `80.6%` | **`0.845`** | **`84.5%`** |

---

## Two Questions for Next Steps
1. **Target venue preference:** Should we tailor this submission first for an NLP venue (e.g., ACL/BEA Workshop, LREC-COLING, RANLP) or an SLA / Language Assessment venue (*Assessing Writing*, *Language Testing*, *Russian Language Journal*)?
2. **Submission vs. data expansion:** Should we finalize and submit this clean Middlebury benchmark (`iteration-0`) as-is, or merge additional corpora (e.g., RuFoLa, `iteration-1`) before submitting?
