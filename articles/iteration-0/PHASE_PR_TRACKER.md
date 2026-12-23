# `iteration-0` Bugfix PR Roadmap & Agent Session Tracker

This file coordinates multi-session agent execution for fixing all verified bugs and methodological gaps from the M.Sc. thesis (`N = 1,138` raw → cleaned `Original_Writing` cohort) into a publishable `iteration-0` benchmark and manuscript.

## Branch & PR Architecture

- **Integration branch:** `bugfix/iteration-0-thesis-fixed`
- **Final merge target:** `articles` (contains `articles/iteration-0/`, `articles/iteration-1/`, `articles/iteration-2/`)
- **Rule:** Each Phase gets its own feature/bugfix branch opened as a PR into `bugfix/iteration-0-thesis-fixed`. Never commit raw student essays, student names, or PII (`data/` is gitignored). Commit only code, notebooks (without raw student text outputs), anonymized aggregate JSON/CSV metrics, and LaTeX/figures.

## Target Publication Tracks
The cleaned `iteration-0` experiments support two complementary article angles:
1. **Track A — NLP Venue (ACL/BEA Workshop, LREC-COLING, RANLP):** Morphologically rich learner-text modeling, ordinal inductive bias (CORAL/CORN vs. MSE/CE), multilingual vs. monolingual encoders (`XLM-R` vs. `DeepPavlov/rubert-base-cased`), length confounding, hybrid fusion, statistical significance.
2. **Track B — SLA / Assessment / Pedagogy Venue (*Assessing Writing*, *Language Testing*, *Russian Language Journal*):** Replacing subjective/ad-hoc grading rubrics with a transparent two-track institutional framework ("Evaluator" Transformer for placement + "Tutor" interpretable linguistic features for formative feedback), plus exam-level holistic scoring aggregation.

---

## PR Checklist & Status

| PR | Branch | Target | Scope | Status |
|---|---|---|---|---|
| **PR #1 (Phase 1)** | `bugfix/iter0-phase1-splits-harness` | `bugfix/iteration-0-thesis-fixed` | Clean dataset prep (remove 84 `/TO STANDARDIZE/` + 6 `/Heritage students/` duplicates, fix 12 unmapped score strings, flag `<10`-word stubs), canonical `StratifiedGroupKFold` by `Student_ID` + inner dev splits, shared `src/eval_utils.py` (OOF saver, CM sanity assertion, coarse 3-band & exam-level eval, paired & cluster bootstrap), updated `01_preprocessing` notebook, unit tests | **MERGED** |
| **PR #1.1 (Phase 1.1)** | `bugfix/iter0-phase1-text-cleaning` | `bugfix/iteration-0-thesis-fixed` | Fix UTF-16 LE decoding for 7 essays (0 null bytes) + strip 25,099 Middlebury XML transcription markup tags (`<corrected>`, `<deleted>`, `<inserted>`, `<latincharacter>`, `<possible>`, `<draft>`, `[unclear]`, transcriber header notes) across 1,000 essays while preserving learner Russian spelling/grammar | **MERGED** |
| **PR #2 (Phase 2)** | `bugfix/iter0-phase2-features-baselines` | `bugfix/iteration-0-thesis-fixed` | Re-align 19 & 24 features to cleaned cohort (document `smog` floor effect), fix Dummy baselines, add Length-only + `Feature-24 + Length` ablation, add `TF-IDF (word+char) + Ridge/CORAL`, complete symmetric 19 vs. 24 matrix (`Ridge`, `LogReg CE`, `Feature-CORAL`, `Feature-CORN` linear & MLP), add `LightGBM` tabular baseline + one-click Colab runner | **MERGED** |
| **PR #3 (Phase 3)** | `bugfix/iter0-phase3-deep-models` | `bugfix/iteration-0-thesis-fixed` | Refactor `05_deep_models/` (`XLM-R` × 4 heads: MSE, CE, CORAL, CORN) to strict nested inner-dev early stopping + outer-test OOF saving + verified `coral_bias` checkpoint reload + expected-rank vs. 0.5-threshold ablation; add `DeepPavlov/rubert-base-cased` (× 4 heads) on identical folds; report 512-token truncation stats + fold-level Colab resume | **MERGED** |
| **PR #4 (Phase 4)** | `bugfix/iter0-phase4-hybrid-fusion` | `bugfix/iteration-0-thesis-fixed` | Fix Early Fusion (`CoralLoss()` batch-mean + matched LR & `Dropout(0.1)`, scaler fit on inner-train only, fold resume); fix Late Fusion (zero re-training on saved `oof_dev` & `oof` preds, tune $\alpha$ strictly on inner-dev + paired/cluster bootstrap vs standalone Deep) | **MERGED** |
| **PR #5 (Phase 5)** | `bugfix/iter0-phase5-eval-plots` | `bugfix/iteration-0-thesis-fixed` | Master `src/reporting.py` + `07_visualizations/evaluate_and_plot_all.ipynb` + `notebooks/run_all_iteration0_colab.ipynb`: auto-generate all 5 LaTeX tables (`mean ± std` + 10k cluster bootstrap $p$-values), all 5 publication figures (class+token dist, CORAL thresholds+CORN weights, verified 8×8 & 3-band CMs with `assert_cm_matches_metrics`, leaderboard with error bars, 5-fold learning curves), anonymized severe-error audit, and PII-free Colab export zip | **MERGED** |
| **PR #5.1 (Phase 5.1)** | `bugfix/iter0-phase5.1-calibrated-coral` | `bugfix/iteration-0-thesis-fixed` | Fix the **Frozen-Threshold Pitfall** discovered in Run 1 (`coral_bias` frozen at `±0.002` under global `lr=1e-5` -> `Thr0.5 QWK=0.44`): add empirical `inner_train` log-odds bias init + differential LR (`backbone=1e-5`, `head_weight=2e-4`, `head_bias=5e-3`, 0 weight decay on biases) + native `threshold_0.5` decode for CORN + cosmetic polish on `fig1`/`fig2`/`fig4` + fast 20-min runner `notebooks/run_phase5_1_calibrated_coral_colab.ipynb` | **MERGED** |
| **PR #6 (Phase 6)** | `bugfix/iter0-phase6-article-rewrite` | `bugfix/iteration-0-thesis-fixed` | Rewrite `articles/iteration-0/main.tex` in ACL/BEA two-column style + verified `references.bib`, embed Phase 5/5.1 tables & figures, document Frozen-Threshold Pitfall + Calibration & Two-Track Evaluator/Tutor framework, remove all fabricated rows/claims/placeholders, add Limitations & Ethics/Privacy statements | **MERGED** |

---

## Phase-by-Phase Acceptance Criteria

### PR #1 (`bugfix/iter0-phase1-splits-harness`)
- [x] `src/data_prep.py` excludes `/TO STANDARDIZE/` (84 twins) and `/Heritage students/` (6 duplicates), fixes all 12 unmapped raw score strings, preserves `Student_ID`, `Year`, `Test_type`, `Prompt`, `exam_id`, `word_count`, `is_stub`.
- [x] Canonical `splits_5fold_group.csv` has **0 `Student_ID` overlap** between `inner_train`, `inner_dev`, and `outer_test` in all 5 folds, and balanced 8-class stratification.
- [x] `src/eval_utils.py` computes QWK, MAE, RMSE, Accuracy, Macro-F1, per-class F1/recall, true 3-band coarse metrics (`{0,1}`, `{2,3,4}`, `{5,6,7}`), exam-level aggregated metrics, paired & student-cluster bootstrap significance tests, and asserts CM metrics == logged CV metrics.
- [x] `notebooks/01_preprocessing/reprocessing_updated_marks_scale.ipynb` updated cleanly to invoke `src/data_prep.py` and run token-length/truncation audit.
- [x] `tests/test_phase1.py` passes 100%, and `results/dataset_audit_summary.json` is verified PII-free.

### PR #2 (`bugfix/iter0-phase2-features-baselines`)
- [x] All baselines consume canonical `splits_5fold_group.csv` and save both outer-test OOF and inner-dev predictions via `src/eval_utils.py`.
- [x] Symmetric Feature-19, Feature-24, and Feature-24+Length pipelines for Ridge (L2), LogReg (CE), Feature-CORAL, Feature-CORN (linear & 2-layer MLP) implemented in `src/tabular_models.py` + notebooks.
- [x] Length-only baseline (`QWK = 0.5625 ± 0.0350`, `0.5722` w/o stubs), Dummy baselines, `TF-IDF (word+char) + Ridge/CORAL`, and `LightGBM` (regression + cumulative ordinal) implemented and verified on Colab (`results/metrics/`).

### PR #3 (`bugfix/iter0-phase3-deep-models`)
- [x] `xlm-roberta-base` and `DeepPavlov/rubert-base-cased` implemented in `src/deep_models.py` on identical outer/inner group splits across MSE, CE, CORAL, CORN heads (with explicit `Dropout(0.1)` and Colab fold-level resume).
- [x] Early stopping (and optional `{1e-5, 2e-5}` LR tuning) strictly on `inner_dev`; OOF predictions, inner-dev predictions, raw logits/probs, and epoch learning curves saved directly from untouched `outer_test`.
- [x] `verify_state_dict_roundtrip()` (`coral_bias` integrity guard) + `assert_cm_matches_metrics()` enforced; both `expected_rank` (`round(sum(probs))`) and `threshold_0.5` (`sum(probs > 0.5)`) decodings logged and verified on Colab (`results/metrics/`).

### PR #4 (`bugfix/iter0-phase4-hybrid-fusion`)
- [x] Early Fusion (`src/fusion.py` + `early_fusion_coral_coral.ipynb`) uses identical batch-mean `CoralLoss`, `Dropout(0.1)`, matched LR, `coral_bias` roundtrip check, and `inner_train`-only Z-score scaling (safe on constant `smog`).
- [x] Late Fusion (`src/fusion.py` + `late_fusion_coral_corn.ipynb` + `run_all_phase4_colab.ipynb`) uses saved `oof_dev` & `oof` predictions of standalone Phase 2/3/5.1 models, tunes $\alpha$ strictly on `inner_dev` (with continuous-MAE tie-breaking), and computes paired & student-cluster bootstrap $p$-values (executed & verified).

### PR #5 (`bugfix/iter0-phase5-eval-plots`)
- [x] Zero hardcoded metrics across all visualization notebooks; every LaTeX table (`tab_dataset`, `tab_feature_baselines`, `tab_deep_and_fusion`, `tab_granularity`, `tab_significance`) and publication figure (`fig1`–`fig5`) generated directly from `results/metrics/*.json` & `results/oof/*.csv` via `src/reporting.py`.
- [x] Every loaded & plotted confusion matrix enforces `assert_cm_matches_metrics()`.
- [x] Paired essay-level & student-cluster bootstrap (10,000 resamples) suite implemented + master one-click Colab runner (`notebooks/run_all_iteration0_colab.ipynb`) ready to execute Phases 2 → 5 and zip PII-free outputs.

### PR #6 (`bugfix/iter0-phase6-article-rewrite`)
- [x] Clean ACL/BEA two-column `articles/iteration-0/main.tex` + verified `articles/iteration-0/references.bib` (zero hallucinated venues/authors).
- [x] Zero fabricated numbers or architecture claims; embeds all 5 verified LaTeX tables + 5 figures + calibration ablation table; includes Limitations & Ethics/Data Privacy sections.
