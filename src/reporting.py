"""Automated, zero-hardcoding evaluation, significance testing, LaTeX tables, and figures (Phase 5).

Reads strictly from verified `results/metrics/*.json`, `results/oof/*.csv`,
`results/dataset_audit_summary.json`, `results/token_length_audit.json`, and
`results/artifacts/tabular_ordinal_weights.json`.

Guarantees:
- Every confusion matrix is verified via `assert_cm_matches_metrics()` before export/plotting.
- Zero hardcoded metrics (prevents Thesis Fig. 7.6 `0.681`, Fig. 7.7/7.8 broken CM, and
  fabricated Table 1 errors permanently).
- Exports clean ACL/BEA `booktabs` LaTeX tables to `articles/iteration-0/tables/` and
  300-DPI PNG + vector PDF figures to `articles/iteration-0/figures/`.
- Pure-Python table & bootstrap functions run anywhere; matplotlib figures run in Colab/Python
  with matplotlib/numpy installed.
"""

from __future__ import annotations

import collections
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data_prep import ACTFL_LABELS, COARSE_BAND_NAMES
from src.eval_utils import (
    NUM_CLASSES,
    assert_cm_matches_metrics,
    paired_bootstrap_test,
)

# Canonical display labels & ordering for tables and leaderboards
MODEL_CATALOG: List[Tuple[str, str, str]] = [
    # (model_name, category, pretty_label)
    ("dummy_mode", "Dummy", "Dummy Mode"),
    ("dummy_mean", "Dummy", "Dummy Mean"),
    ("dummy_median", "Dummy", "Dummy Median"),
    ("length_only_ridge", "Length & Text Baselines", "Length-Only (Ridge)"),
    ("tfidf_word_char_ridge", "Length & Text Baselines", "TF-IDF Word+Char (Ridge)"),
    ("tfidf_word_char_coral", "Length & Text Baselines", "TF-IDF Word+Char (CORAL)"),
    ("feat19_ridge", "Feature-19 (Core)", "Feature-19 Ridge (MSE)"),
    ("feat19_logreg_ce", "Feature-19 (Core)", "Feature-19 LogReg (CE)"),
    ("feat19_coral_linear", "Feature-19 (Core)", "Feature-19 CORAL (Linear)"),
    ("feat19_coral_mlp", "Feature-19 (Core)", "Feature-19 CORAL (MLP)"),
    ("feat19_corn_linear", "Feature-19 (Core)", "Feature-19 CORN (Linear)"),
    ("feat19_corn_mlp", "Feature-19 (Core)", "Feature-19 CORN (MLP)"),
    ("feat24_ridge", "Feature-24 (+CEFR)", "Feature-24 Ridge (MSE)"),
    ("feat24_logreg_ce", "Feature-24 (+CEFR)", "Feature-24 LogReg (CE)"),
    ("feat24_coral_linear", "Feature-24 (+CEFR)", "Feature-24 CORAL (Linear)"),
    ("feat24_coral_mlp", "Feature-24 (+CEFR)", "Feature-24 CORAL (MLP)"),
    ("feat24_corn_linear", "Feature-24 (+CEFR)", "Feature-24 CORN (Linear)"),
    ("feat24_corn_mlp", "Feature-24 (+CEFR)", "Feature-24 CORN (MLP)"),
    ("lgbm_reg_feat24", "Feature-24 (+CEFR)", "LightGBM Regressor (24)"),
    ("lgbm_ordinal_feat24", "Feature-24 (+CEFR)", "LightGBM Ordinal (24)"),
    ("feat24_plus_len_ridge", "Feature-24 + Length Ablation", "Feature-24+Len Ridge"),
    ("feat24_plus_len_logreg_ce", "Feature-24 + Length Ablation", "Feature-24+Len LogReg (CE)"),
    ("feat24_plus_len_coral_linear", "Feature-24 + Length Ablation", "Feature-24+Len CORAL (Linear)"),
    ("feat24_plus_len_corn_linear", "Feature-24 + Length Ablation", "Feature-24+Len CORN (Linear)"),
    ("lgbm_reg_feat24_plus_len", "Feature-24 + Length Ablation", "LightGBM Reg (24+Len)"),
    ("lgbm_ordinal_feat24_plus_len", "Feature-24 + Length Ablation", "LightGBM Ordinal (24+Len)"),
    ("xlmr_mse", "XLM-RoBERTa-base", "XLM-R + Linear (MSE)"),
    ("xlmr_ce", "XLM-RoBERTa-base", "XLM-R + Softmax (CE)"),
    ("xlmr_corn", "XLM-RoBERTa-base", "XLM-R + CORN (Naive)"),
    ("xlmr_corn_cal", "XLM-RoBERTa-base", "XLM-R + CORN (Calibrated)"),
    ("xlmr_coral", "XLM-RoBERTa-base", "XLM-R + CORAL (Naive)"),
    ("xlmr_coral_cal", "XLM-RoBERTa-base", "XLM-R + CORAL (Calibrated)"),
    ("rubert_mse", "DeepPavlov/rubert-base-cased", "ruBERT + Linear (MSE)"),
    ("rubert_ce", "DeepPavlov/rubert-base-cased", "ruBERT + Softmax (CE)"),
    ("rubert_corn", "DeepPavlov/rubert-base-cased", "ruBERT + CORN (Naive)"),
    ("rubert_corn_cal", "DeepPavlov/rubert-base-cased", "ruBERT + CORN (Calibrated)"),
    ("rubert_coral", "DeepPavlov/rubert-base-cased", "ruBERT + CORAL (Naive)"),
    ("rubert_coral_cal", "DeepPavlov/rubert-base-cased", "ruBERT + CORAL (Calibrated)"),
    ("early_fusion_xlmr_coral", "Hybrid Fusion", "Early Fusion (XLM-R + 24 + CORAL Naive)"),
    ("early_fusion_xlmr_coral_cal", "Hybrid Fusion", "Early Fusion (XLM-R + 24 + CORAL Cal.)"),
    ("early_fusion_rubert_coral", "Hybrid Fusion", "Early Fusion (ruBERT + 24 + CORAL Naive)"),
    ("early_fusion_rubert_coral_cal", "Hybrid Fusion", "Early Fusion (ruBERT + 24 + CORAL Cal.)"),
    ("late_fusion_xlmr_coral__feat24_corn", "Hybrid Fusion", "Late Fusion (XLM-R Naive + Feat-CORN)"),
    ("late_fusion_xlmr_coral__lgbm_ordinal", "Hybrid Fusion", "Late Fusion (XLM-R Naive + LGBM-Ord)"),
    ("late_fusion_rubert_coral__feat24_corn", "Hybrid Fusion", "Late Fusion (ruBERT Naive + Feat-CORN)"),
    ("late_fusion_rubert_coral__lgbm_ordinal", "Hybrid Fusion", "Late Fusion (ruBERT Naive + LGBM-Ord)"),
    ("late_fusion_xlmr_coral__rubert_coral", "Hybrid Fusion", "Late Fusion (XLM-R + ruBERT Naive)"),
    ("late_fusion_xlmr_coral_cal__feat24_corn", "Hybrid Fusion", "Late Fusion (XLM-R Cal. + Feat-CORN)"),
    ("late_fusion_xlmr_coral_cal__lgbm_ordinal", "Hybrid Fusion", "Late Fusion (XLM-R Cal. + LGBM-Ord)"),
    ("late_fusion_rubert_coral_cal__feat24_corn", "Hybrid Fusion", "Late Fusion (ruBERT Cal. + Feat-CORN)"),
    ("late_fusion_rubert_coral_cal__lgbm_ordinal", "Hybrid Fusion", "Late Fusion (ruBERT Cal. + LGBM-Ord)"),
    ("late_fusion_xlmr_coral_cal__rubert_coral_cal", "Hybrid Fusion", "Late Fusion (XLM-R + ruBERT Cal.)"),
    ("late_fusion_best_deep__best_feat", "Hybrid Fusion", "Late Fusion (Auto Best Deep + Feat)"),
]

KEY_SIGNIFICANCE_PAIRS: List[Tuple[str, str, str]] = [
    ("xlmr_coral_cal", "xlmr_coral", "Calibration: XLM-R CORAL Cal. vs. Naive"),
    ("rubert_coral_cal", "rubert_coral", "Calibration: ruBERT CORAL Cal. vs. Naive"),
    ("xlmr_coral_cal", "xlmr_ce", "RQ2: XLM-R CORAL (Cal.) vs. Cross-Entropy"),
    ("xlmr_coral_cal", "xlmr_mse", "RQ2: XLM-R CORAL (Cal.) vs. MSE"),
    ("xlmr_coral_cal", "xlmr_corn_cal", "RQ2: XLM-R CORAL (Cal.) vs. CORN (Cal.)"),
    ("rubert_coral_cal", "rubert_ce", "RQ2: ruBERT CORAL (Cal.) vs. Cross-Entropy"),
    ("rubert_coral_cal", "rubert_mse", "RQ2: ruBERT CORAL (Cal.) vs. MSE"),
    ("rubert_corn_cal", "rubert_ce", "RQ2: ruBERT CORN (Cal.) vs. Cross-Entropy"),
    ("rubert_coral_cal", "xlmr_coral_cal", "Backbone: ruBERT vs. XLM-R (Cal. CORAL)"),
    ("xlmr_coral_cal", "feat24_corn_linear", "RQ1: XLM-R CORAL (Cal.) vs. Feature-24 CORN"),
    ("xlmr_coral_cal", "feat24_plus_len_ridge", "RQ1: XLM-R CORAL (Cal.) vs. Feat-24+Len"),
    ("xlmr_coral_cal", "lgbm_ordinal_feat24", "RQ1: XLM-R CORAL (Cal.) vs. LightGBM Ord."),
    ("xlmr_coral_cal", "tfidf_word_char_ridge", "RQ1: XLM-R CORAL (Cal.) vs. TF-IDF Ridge"),
    ("early_fusion_xlmr_coral_cal", "xlmr_coral_cal", "RQ3: Early Fusion (Cal.) vs. XLM-R CORAL"),
    ("late_fusion_xlmr_coral_cal__feat24_corn", "xlmr_coral_cal", "RQ3: Late Fusion (Cal.) vs. XLM-R CORAL"),
    ("late_fusion_xlmr_coral_cal__rubert_coral_cal", "xlmr_coral_cal", "Ensemble: XLM-R+ruBERT (Cal.) vs. XLM-R"),
    ("xlmr_coral", "xlmr_ce", "RQ2 (Naive): XLM-R CORAL vs. Cross-Entropy"),
    ("xlmr_coral", "xlmr_mse", "RQ2 (Naive): XLM-R CORAL vs. MSE"),
    ("rubert_coral", "rubert_ce", "RQ2 (Naive): ruBERT CORAL vs. Cross-Entropy"),
    ("rubert_coral", "xlmr_coral", "Backbone (Naive): ruBERT vs. XLM-R CORAL"),
    ("feat24_coral_linear", "feat24_ridge", "RQ2 (Tabular): Feature-24 CORAL vs. Ridge"),
    ("feat24_plus_len_ridge", "feat24_ridge", "Length Ablation: Feat-24+Len vs. Feat-24"),
    ("feat24_ridge", "length_only_ridge", "Linguistic Signal: Feat-24 vs. Length-Only"),
]


def load_all_model_metrics(
    results_dir: Path = Path("results"),
    verify_cms: bool = True,
    exclude_no_stubs: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Load all saved model metrics JSONs and assert confusion matrix fidelity on every one."""
    metrics_dir = results_dir / "metrics"
    if not metrics_dir.exists():
        return {}

    loaded: Dict[str, Dict[str, Any]] = {}
    for jpath in sorted(metrics_dir.glob("*.json")):
        name = jpath.stem
        if exclude_no_stubs and name.endswith("_no_stubs"):
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        if verify_cms:
            fine = data["pooled_oof_fine_8class"]
            coarse = data["pooled_oof_coarse_3band"]
            assert_cm_matches_metrics(fine["confusion_matrix"], fine)
            assert_cm_matches_metrics(coarse["confusion_matrix"], coarse)
        loaded[name] = data
    return loaded


def _load_oof_aligned(results_dir: Path, model_a: str, model_b: str) -> Tuple[List[int], List[int], List[int], List[str]]:
    p_a = results_dir / "oof" / f"{model_a}.csv"
    p_b = results_dir / "oof" / f"{model_b}.csv"
    with p_a.open("r", encoding="utf-8") as fa:
        rows_a = {int(r["essay_idx"]): r for r in csv.DictReader(fa)}
    with p_b.open("r", encoding="utf-8") as fb:
        rows_b = {int(r["essay_idx"]): r for r in csv.DictReader(fb)}

    ids = sorted(rows_a.keys())
    assert ids == sorted(rows_b.keys()), f"OOF essay_idx mismatch between {model_a} and {model_b}"
    yt, pa, pb, cids = [], [], [], []
    for i in ids:
        assert int(rows_a[i]["y_true"]) == int(rows_b[i]["y_true"])
        assert rows_a[i]["Student_ID"] == rows_b[i]["Student_ID"]
        yt.append(int(rows_a[i]["y_true"]))
        pa.append(int(rows_a[i]["y_pred_int"]))
        pb.append(int(rows_b[i]["y_pred_int"]))
        cids.append(str(rows_a[i]["Student_ID"]))
    return yt, pa, pb, cids


def run_significance_suite(
    results_dir: Path = Path("results"),
    pairs: Sequence[Tuple[str, str, str]] = KEY_SIGNIFICANCE_PAIRS,
    n_boot: int = 10000,
    seed: int = 42,
    out_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Run paired essay-level AND student-cluster bootstrap tests across all available pairs."""
    oof_dir = results_dir / "oof"
    results: List[Dict[str, Any]] = []
    for idx, (ma, mb, desc) in enumerate(pairs):
        if not ((oof_dir / f"{ma}.csv").exists() and (oof_dir / f"{mb}.csv").exists()):
            continue
        yt, pa, pb, cids = _load_oof_aligned(results_dir, ma, mb)
        qwk_essay = paired_bootstrap_test(yt, pa, pb, metric="qwk", n_boot=n_boot, seed=seed + idx)
        qwk_cluster = paired_bootstrap_test(yt, pa, pb, metric="qwk", n_boot=n_boot, seed=seed + idx, cluster_ids=cids)
        mae_cluster = paired_bootstrap_test(yt, pa, pb, metric="mae", n_boot=n_boot, seed=seed + idx, cluster_ids=cids)
        results.append({
            "comparison": desc,
            "model_a": ma,
            "model_b": mb,
            "n_essays": len(yt),
            "n_students": len(set(cids)),
            "qwk_essay_bootstrap": qwk_essay,
            "qwk_student_cluster_bootstrap": qwk_cluster,
            "mae_student_cluster_bootstrap": mae_cluster,
        })

    if out_path is None:
        out_path = results_dir / "significance_tests.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_pm(mean_std: Dict[str, float], digits: int = 3) -> str:
    return f"{mean_std['mean']:.{digits}f} $\\pm$ {mean_std['std']:.{digits}f}"


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def export_all_latex_tables(
    results_dir: Path = Path("results"),
    out_dir: Path = Path("articles/iteration-0/tables"),
    significance_results: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Path]:
    """Auto-generate clean ACL/BEA booktabs LaTeX tables directly from verified JSON outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    # 1. Dataset Distribution Table (tab_dataset.tex)
    audit_path = results_dir / "dataset_audit_summary.json"
    tok_path = results_dir / "token_length_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        ds = audit["dataset_stats"]
        dist = ds["label_distribution_0_to_7"]
        total = ds["n_essays"]
        tok_data = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.exists() else {}
        xlmr_tok = tok_data.get("xlm-roberta-base", {}).get("per_class", {})

        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{rllrr" + ("r" if xlmr_tok else "") + "}",
            "\\toprule",
            "\\textbf{ID} & \\textbf{ACTFL Level} & \\textbf{Band} & \\textbf{N} & \\textbf{Share}"
            + (" & \\textbf{$>$512 tok}" if xlmr_tok else "")
            + " \\\\",
            "\\midrule",
        ]
        band_for = {0: "Nov.", 1: "Nov.", 2: "Int.", 3: "Int.", 4: "Int.", 5: "Adv.", 6: "Adv.", 7: "Adv."}
        for k in range(NUM_CLASSES):
            cnt = int(dist.get(str(k), dist.get(k, 0)))
            pct = 100.0 * cnt / max(total, 1)
            extra = f" & {xlmr_tok[str(k)]['pct_over_max_len']:.1f}\\%" if xlmr_tok and str(k) in xlmr_tok else ""
            lines.append(f"{k} & {ACTFL_LABELS[k]} & {band_for[k]} & {cnt} & {pct:.1f}\\%{extra} \\\\")
        tot_extra = (
            f" & {tok_data['xlm-roberta-base']['pct_over_max_len']:.1f}\\%"
            if xlmr_tok and "xlm-roberta-base" in tok_data
            else ""
        )
        lines.extend([
            "\\midrule",
            f"\\multicolumn{{3}}{{l}}{{\\textbf{{Total}} ({ds['n_unique_students']} students, {ds['n_unique_exams']} exams)}} & \\textbf{{{total}}} & \\textbf{{100.0\\%}}{tot_extra} \\\\",
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Middlebury Russian L2 corpus distribution across the eight observed ACTFL proficiency levels and XLM-R $>$512-token truncation rates.}",
            "\\label{tab:dataset}",
            "\\end{table}",
        ])
        p = out_dir / "tab_dataset.tex"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["tab_dataset"] = p

    all_metrics = load_all_model_metrics(results_dir, verify_cms=True)
    if not all_metrics:
        return written

    def _write_model_table(
        filename: str,
        categories: Sequence[str],
        caption: str,
        label: str,
        include_acc: bool = False,
    ) -> Optional[Path]:
        rows_spec = [
            (mname, cat, pretty)
            for mname, cat, pretty in MODEL_CATALOG
            if cat in categories and mname in all_metrics
        ]
        if not rows_spec:
            return None

        best_qwk = max(all_metrics[m]["cv_fold_mean_std"]["qwk"]["mean"] for m, _, _ in rows_spec)
        best_mae = min(all_metrics[m]["cv_fold_mean_std"]["mae"]["mean"] for m, _, _ in rows_spec)

        cols_hdr = "l" + ("c" * (6 if include_acc else 5))
        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            f"\\begin{{tabular}}{{{cols_hdr}}}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{QWK} $\\uparrow$ & \\textbf{MAE} $\\downarrow$ & \\textbf{RMSE} $\\downarrow$"
            + (" & \\textbf{Acc}" if include_acc else "")
            + " & \\textbf{Coarse Acc} & \\textbf{Exam QWK} \\\\",
            "\\midrule",
        ]
        prev_cat = None
        for mname, cat, pretty in rows_spec:
            if prev_cat is not None and cat != prev_cat:
                lines.append("\\midrule")
            prev_cat = cat
            d = all_metrics[mname]
            cv = d["cv_fold_mean_std"]
            q_str = _fmt_pm(cv["qwk"])
            m_str = _fmt_pm(cv["mae"])
            if abs(cv["qwk"]["mean"] - best_qwk) < 1e-6 and best_qwk > 0:
                q_str = f"\\textbf{{{q_str}}}"
            if abs(cv["mae"]["mean"] - best_mae) < 1e-6:
                m_str = f"\\textbf{{{m_str}}}"
            rmse_str = f"{cv['rmse']['mean']:.3f}"
            acc_col = f" & {cv['accuracy']['mean']:.3f}" if include_acc else ""
            coarse_acc = f"{100.0 * d['pooled_oof_coarse_3band']['accuracy']:.1f}\\%"
            exam_qwk = f"{d['exam_level_oof']['fine_8class']['qwk']:.3f}" if "exam_level_oof" in d else "--"
            lines.append(f"{_tex_escape(pretty)} & {q_str} & {m_str} & {rmse_str}{acc_col} & {coarse_acc} & {exam_qwk} \\\\")

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\end{table*}",
        ])
        p = out_dir / filename
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    # 2. Feature & Non-Deep Baselines Table
    p_feat = _write_model_table(
        filename="tab_feature_baselines.tex",
        categories=("Dummy", "Length & Text Baselines", "Feature-19 (Core)", "Feature-24 (+CEFR)", "Feature-24 + Length Ablation"),
        caption="Non-deep baselines, linguistic feature models (19 vs. 24 vs. 24+Length), TF-IDF, and LightGBM across leak-free 5-fold nested group CV (mean $\\pm$ std).",
        label="tab:feature_baselines",
        include_acc=False,
    )
    if p_feat:
        written["tab_feature_baselines"] = p_feat

    # 3. Deep Transformers & Hybrid Fusion Table
    p_deep = _write_model_table(
        filename="tab_deep_and_fusion.tex",
        categories=("XLM-RoBERTa-base", "DeepPavlov/rubert-base-cased", "Hybrid Fusion"),
        caption="Fine-tuned Transformers (multilingual XLM-RoBERTa-base vs. Russian monolingual DeepPavlov/rubert-base-cased) and unconfounded Hybrid Fusion across leak-free 5-fold nested group CV.",
        label="tab:deep_and_fusion",
        include_acc=True,
    )
    if p_deep:
        written["tab_deep_and_fusion"] = p_deep

    # 4. Granularity Table (Best Model: Fine 8-Class vs True 3-Band Coarse vs Exam-Level Holistic)
    non_dummy = {k: v for k, v in all_metrics.items() if not k.startswith("dummy_")}
    if non_dummy:
        best_name = max(non_dummy, key=lambda k: non_dummy[k]["cv_fold_mean_std"]["qwk"]["mean"])
        bd = non_dummy[best_name]
        fine = bd["pooled_oof_fine_8class"]
        coarse = bd["pooled_oof_coarse_3band"]
        exam_f = bd.get("exam_level_oof", {}).get("fine_8class")
        exam_c = bd.get("exam_level_oof", {}).get("coarse_3band")

        pretty_map = {m: p for m, _, p in MODEL_CATALOG}
        best_pretty = _tex_escape(pretty_map.get(best_name, best_name))
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "\\textbf{Evaluation Level} & \\textbf{N} & \\textbf{Acc} & \\textbf{QWK} & \\textbf{MAE} & \\textbf{RMSE} \\\\",
            "\\midrule",
            f"Essay Fine (8 ACTFL) & {fine['n']} & {100*fine['accuracy']:.1f}\\% & {fine['qwk']:.3f} & {fine['mae']:.3f} & {fine['rmse']:.3f} \\\\",
            f"Essay Coarse (3 Band) & {coarse['n']} & {100*coarse['accuracy']:.1f}\\% & {coarse['qwk']:.3f} & {coarse['mae']:.3f} & {coarse['rmse']:.3f} \\\\",
        ]
        if exam_f and exam_c:
            lines.append(f"Exam Holistic (8 ACTFL) & {exam_f['n']} & {100*exam_f['accuracy']:.1f}\\% & {exam_f['qwk']:.3f} & {exam_f['mae']:.3f} & {exam_f['rmse']:.3f} \\\\")
            lines.append(f"Exam Holistic (3 Band) & {exam_c['n']} & {100*exam_c['accuracy']:.1f}\\% & {exam_c['qwk']:.3f} & {exam_c['mae']:.3f} & {exam_c['rmse']:.3f} \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            f"\\caption{{Verified OOF granularity evaluation for our best system ({best_pretty}) using true ACTFL bands (Novice \\{{0,1\\}}, Intermediate \\{{2,3,4\\}}, Advanced \\{{5,6,7\\}}).}}",
            "\\label{tab:granularity}",
            "\\end{table}",
        ])
        p_gran = out_dir / "tab_granularity.tex"
        p_gran.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["tab_granularity"] = p_gran

    # 5. Significance Testing Table (tab_significance.tex)
    if significance_results is None:
        sig_path = results_dir / "significance_tests.json"
        if sig_path.exists():
            significance_results = json.loads(sig_path.read_text(encoding="utf-8"))
    if significance_results:
        lines = [
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\textbf{Comparison (A vs. B)} & $\\Delta$\\textbf{QWK} & \\textbf{95\\% Cluster CI} & $p_{\\text{cluster}}$ (QWK) & $\\Delta$\\textbf{MAE} ($p_{\\text{cluster}}$) \\\\",
            "\\midrule",
        ]
        for sr in significance_results:
            qc = sr["qwk_student_cluster_bootstrap"]
            mc = sr["mae_student_cluster_bootstrap"]
            stars_q = _p_stars(qc["p_value_two_sided"])
            stars_m = _p_stars(mc["p_value_two_sided"])
            lines.append(
                f"{_tex_escape(sr['comparison'])} & {qc['delta_a_minus_b']:+.4f}{stars_q} & "
                f"[{qc['ci95_low']:+.4f}, {qc['ci95_high']:+.4f}] & {qc['p_value_two_sided']:.4f} & "
                f"{mc['delta_a_minus_b']:+.4f}{stars_m} ({mc['p_value_two_sided']:.4f}) \\\\"
            )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Student-cluster paired bootstrap significance tests (10,000 resamples grouped by \\texttt{Student\\_ID}; * $p<0.05$, ** $p<0.01$, *** $p<0.001$).}",
            "\\label{tab:significance}",
            "\\end{table*}",
        ])
        p_sig = out_dir / "tab_significance.tex"
        p_sig.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["tab_significance"] = p_sig

    return written


def export_severe_errors_audit(
    model_name: str,
    results_dir: Path = Path("results"),
    clean_data_path: Path = Path("data/processed/training_data_clean.csv"),
    private_review_csv: Path = Path("data/processed/severe_errors_for_manual_review.csv"),
    min_abs_error: int = 2,
) -> Dict[str, Any]:
    """Export strictly PII-free severe-error breakdown + private local CSV for qualitative inspection."""
    oof_path = results_dir / "oof" / f"{model_name}.csv"
    with oof_path.open("r", encoding="utf-8") as f:
        oof_rows = list(csv.DictReader(f))

    meta_by_idx: Dict[int, Dict[str, Any]] = {}
    if clean_data_path.exists():
        with clean_data_path.open("r", encoding="utf-8") as f:
            meta_by_idx = {int(r["essay_idx"]): r for r in csv.DictReader(f)}

    abs_err_hist: collections.Counter = collections.Counter()
    severe_by_true: collections.Counter = collections.Counter()
    severe_by_prompt: collections.Counter = collections.Counter()
    severe_stubs = 0
    over_pred_severe = 0
    under_pred_severe = 0
    review_rows: List[Dict[str, Any]] = []

    for r in oof_rows:
        idx = int(r["essay_idx"])
        yt = int(r["y_true"])
        yp = int(r["y_pred_int"])
        diff = yp - yt
        ae = abs(diff)
        abs_err_hist[str(ae)] += 1
        if ae >= min_abs_error:
            severe_by_true[str(yt)] += 1
            if diff > 0:
                over_pred_severe += 1
            else:
                under_pred_severe += 1
            m = meta_by_idx.get(idx, {})
            if m:
                severe_by_prompt[m.get("Prompt", "Unknown")] += 1
                if int(m.get("is_stub", 0)) == 1:
                    severe_stubs += 1
                review_rows.append({
                    "essay_idx": idx,
                    "fold": r["fold"],
                    "Year": m.get("Year", ""),
                    "Test_type": m.get("Test_type", ""),
                    "Prompt": m.get("Prompt", ""),
                    "word_count": m.get("word_count", ""),
                    "is_stub": m.get("is_stub", ""),
                    "y_true": yt,
                    "y_pred_int": yp,
                    "y_pred_cont": r["y_pred_cont"],
                    "abs_error": ae,
                    "excerpt_first_300_chars": m.get("text", "")[:300].replace("\n", " "),
                })

    if review_rows:
        review_rows.sort(key=lambda x: (-int(x["abs_error"]), int(x["essay_idx"])))
        private_review_csv.parent.mkdir(parents=True, exist_ok=True)
        with private_review_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(review_rows[0].keys()))
            w.writeheader()
            w.writerows(review_rows)

    n = len(oof_rows)
    summary = {
        "model_name": model_name,
        "n_essays": n,
        "exact_match_pct": round(100.0 * abs_err_hist["0"] / max(n, 1), 2),
        "within_1_level_pct": round(100.0 * (abs_err_hist["0"] + abs_err_hist["1"]) / max(n, 1), 2),
        "abs_error_histogram": dict(sorted(abs_err_hist.items(), key=lambda kv: int(kv[0]))),
        "severe_threshold": min_abs_error,
        "n_severe_errors": sum(severe_by_true.values()),
        "n_catastrophic_ge3": sum(cnt for k, cnt in abs_err_hist.items() if int(k) >= 3),
        "severe_over_predictions": over_pred_severe,
        "severe_under_predictions": under_pred_severe,
        "severe_among_stubs": severe_stubs,
        "severe_by_true_label": dict(sorted(severe_by_true.items(), key=lambda kv: int(kv[0]))),
        "severe_by_prompt": dict(sorted(severe_by_prompt.items())),
    }
    out_json = results_dir / "severe_errors_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Publication-Grade Figure Generators (lazy matplotlib/numpy imports)
# ---------------------------------------------------------------------------
def _save_fig(fig: Any, fig_dir: Path, stem: str) -> Tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_p = fig_dir / f"{stem}.png"
    pdf_p = fig_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    return png_p, pdf_p


def generate_all_figures(
    results_dir: Path = Path("results"),
    fig_dir: Path = Path("articles/iteration-0/figures"),
    best_model_override: Optional[str] = None,
) -> Dict[str, str]:
    """Generate all 5 verified publication-grade figures (300-DPI PNG + vector PDF)."""
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })

    saved: Dict[str, str] = {}
    all_metrics = load_all_model_metrics(results_dir, verify_cms=True)

    # --- Fig 1: Class Distribution & Token/Word Length Profile ---
    audit_path = results_dir / "dataset_audit_summary.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        dist = audit["dataset_stats"]["label_distribution_0_to_7"]
        counts = [int(dist.get(str(k), dist.get(k, 0))) for k in range(NUM_CLASSES)]
        band_colors = ["#4c72b0", "#4c72b0", "#55a868", "#55a868", "#55a868", "#c44e52", "#c44e52", "#c44e52"]

        tok_path = results_dir / "token_length_audit.json"
        has_tok = tok_path.exists()
        fig, axes = plt.subplots(1, 2 if has_tok else 1, figsize=(11 if has_tok else 6.5, 4.2))
        ax0 = axes[0] if has_tok else axes
        x = np.arange(NUM_CLASSES)
        short_actfl = ["0\nNM", "1\nNH", "2\nIL", "3\nIM", "4\nIH", "5\nAL", "6\nAM", "7\nAH"]
        bars = ax0.bar(x, counts, color=band_colors, edgecolor="black", linewidth=0.6)
        ax0.set_xticks(x)
        ax0.set_xticklabels(short_actfl, fontsize=8.5)
        ax0.set_ylabel("Number of Essays")
        ax0.set_ylim(0, max(counts) * 1.14)
        ax0.set_title("(a) ACTFL Proficiency Distribution (N = 1,092)")
        ax0.grid(axis="y", linestyle="--", alpha=0.35)
        from matplotlib.patches import Patch

        ax0.legend(
            handles=[
                Patch(facecolor="#4c72b0", edgecolor="black", label="Novice {0,1}"),
                Patch(facecolor="#55a868", edgecolor="black", label="Intermediate {2–4}"),
                Patch(facecolor="#c44e52", edgecolor="black", label="Advanced {5–7}"),
            ],
            loc="upper right",
            frameon=True,
            fontsize=8,
        )
        for b, c in zip(bars, counts):
            ax0.text(b.get_x() + b.get_width() / 2, c + 5, str(c), ha="center", va="bottom", fontsize=8.5)

        if has_tok:
            ax1 = axes[1]
            tok = json.loads(tok_path.read_text(encoding="utf-8"))
            for backbone, color, marker in (("xlm-roberta-base", "#4c72b0", "o"), ("DeepPavlov/rubert-base-cased", "#dd8452", "s")):
                if backbone not in tok:
                    continue
                pc = tok[backbone]["per_class"]
                meds = [pc[str(k)]["median"] for k in range(NUM_CLASSES)]
                p95s = [pc[str(k)]["p95"] for k in range(NUM_CLASSES)]
                lbl = "XLM-R" if "xlm" in backbone else "ruBERT"
                ax1.plot(x, meds, marker=marker, color=color, linewidth=2, label=f"{lbl} median")
                ax1.plot(x, p95s, marker=marker, color=color, linestyle="--", alpha=0.7, label=f"{lbl} p95")
            ax1.axhline(512, color="crimson", linestyle=":", linewidth=1.6, label="512-token cutoff")
            ax1.set_xticks(x)
            ax1.set_xticklabels([str(k) for k in range(NUM_CLASSES)])
            ax1.set_xlabel("ACTFL Level (0 = NM .. 7 = AH)")
            ax1.set_ylabel("Subword Token Count")
            ax1.set_title("(b) Subword Length by Proficiency Level")
            ax1.grid(True, linestyle="--", alpha=0.35)
            ax1.legend(loc="upper left", frameon=True)

        fig.tight_layout()
        png_p, _ = _save_fig(fig, fig_dir, "fig1_dataset_and_lengths")
        plt.close(fig)
        saved["fig1"] = str(png_p)

    # --- Fig 2: Learned CORAL Thresholds & Feature-CORN Boundary Weight Heatmap ---
    art_path = results_dir / "artifacts" / "tabular_ordinal_weights.json"
    if art_path.exists():
        arts = json.loads(art_path.read_text(encoding="utf-8"))
        coral_art = arts.get("feat24_coral_linear")
        corn_art = arts.get("feat24_corn_linear")
        if coral_art and corn_art:
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.35]})
            # Panel (a): mean ± std of learned thresholds (-bias) across 5 folds
            b_mat = np.array([-np.array(f["biases"]) for f in coral_art["folds"].values()])
            t_mean = np.sort(b_mat.mean(axis=0))
            t_std = b_mat.std(axis=0)
            ax0.axhline(0.0, color="gray", alpha=0.5, zorder=1)
            ax0.errorbar(t_mean, np.zeros_like(t_mean), xerr=t_std, fmt="o", color="#c44e52", ecolor="black", capsize=4, markersize=8, zorder=3, label="Feature-CORAL (5-fold)")
            for i, tm in enumerate(t_mean):
                ax0.annotate(f"$\\tau_{i}$", (tm, 0.045 if i % 2 == 0 else -0.075), ha="center", fontsize=8.5, fontweight="bold")
            # Overlay Naive vs Calibrated Deep CORAL learned thresholds
            deep_tracks = [
                ("xlmr_coral", 0.24, "#999999", "x", "XLM-R CORAL Naive (frozen ≈ 0)"),
                ("xlmr_coral_cal", 0.12, "#4c72b0", "s", "XLM-R CORAL Calibrated"),
                ("rubert_coral_cal", -0.14, "#55a868", "D", "ruBERT CORAL Calibrated"),
            ]
            if "xlmr_coral_cal" not in all_metrics and "rubert_coral" in all_metrics:
                deep_tracks = [
                    ("xlmr_coral", 0.14, "#4c72b0", "s", "XLM-R CORAL (Naive)"),
                    ("rubert_coral", -0.14, "#55a868", "D", "ruBERT CORAL (Naive)"),
                ]
            for deep_k, y_off, col, mkr, lbl in deep_tracks:
                if deep_k in all_metrics:
                    fdiag = all_metrics[deep_k].get("metadata", {}).get("fold_diagnostics", {})
                    db = [np.sort(-np.array(fd["learned_coral_biases"])) for fd in fdiag.values() if "learned_coral_biases" in fd]
                    if db:
                        dm = np.mean(db, axis=0)
                        ds = np.std(db, axis=0)
                        ax0.axhline(y_off, color="gray", alpha=0.35, zorder=1)
                        ax0.errorbar(dm, np.full_like(dm, y_off), xerr=ds, fmt=mkr, color=col, ecolor="black", capsize=3, markersize=6.5, zorder=3, label=lbl)
            ax0.set_ylim(-0.28, 0.34)
            ax0.set_yticks([])
            ax0.set_xlabel("Learned Latent Threshold Position ($-b_k$)")
            ax0.set_title("(a) Learned CORAL Thresholds (Naive vs. Calibrated)")
            ax0.legend(loc="lower right", frameon=True, fontsize=8)
            ax0.grid(axis="x", linestyle="--", alpha=0.35)

            # Panel (b): Feature-CORN boundary weight heatmap (mean across 5 folds)
            w_folds = np.array([np.array(f["weights"]) for f in corn_art["folds"].values()])  # [5, 7, 24]
            w_mean = w_folds.mean(axis=0).T  # [24, 7]
            vmax = float(np.max(np.abs(w_mean))) or 1.0
            im = ax1.imshow(w_mean, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            ax1.set_xticks(range(7))
            ax1.set_xticklabels([f"{k}>{k+1}" for k in range(7)])
            ax1.set_yticks(range(len(corn_art["features"])))
            ax1.set_yticklabels(corn_art["features"], fontsize=7.5)
            ax1.set_xlabel("Proficiency Threshold Transition")
            ax1.set_title("(b) Feature-CORN Weight Evolution (5-Fold Mean)")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

            fig.tight_layout()
            png_p, _ = _save_fig(fig, fig_dir, "fig2_ordinal_thresholds_and_weights")
            plt.close(fig)
            saved["fig2"] = str(png_p)

    # --- Fig 3: Verified 8x8 Fine & 3x3 Coarse Confusion Matrices (Best Model) ---
    non_dummy = {k: v for k, v in all_metrics.items() if not k.startswith("dummy_")}
    if non_dummy:
        best_name = best_model_override or max(non_dummy, key=lambda k: non_dummy[k]["cv_fold_mean_std"]["qwk"]["mean"])
        bd = non_dummy[best_name]
        fine = bd["pooled_oof_fine_8class"]
        coarse = bd["pooled_oof_coarse_3band"]
        # Re-assert immediately before rendering so Figure 7.7 can NEVER happen again
        assert_cm_matches_metrics(fine["confusion_matrix"], fine)
        assert_cm_matches_metrics(coarse["confusion_matrix"], coarse)

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
        for ax, cm_raw, tick_labels, title in (
            (ax0, np.array(fine["confusion_matrix"]), [str(k) for k in range(8)], f"(a) 8-Class OOF CM: {best_name}\n(QWK={fine['qwk']:.3f}, MAE={fine['mae']:.3f}, Acc={100*fine['accuracy']:.1f}%)"),
            (ax1, np.array(coarse["confusion_matrix"]), [COARSE_BAND_NAMES[k] for k in range(3)], f"(b) True 3-Band Coarse OOF CM\n(Acc={100*coarse['accuracy']:.1f}%, QWK={coarse['qwk']:.3f}, MAE={coarse['mae']:.3f})"),
        ):
            row_sums = cm_raw.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm_raw, np.maximum(row_sums, 1), dtype=float)
            ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_xticks(range(len(tick_labels)))
            ax.set_yticks(range(len(tick_labels)))
            ax.set_xticklabels(tick_labels)
            ax.set_yticklabels(tick_labels)
            ax.set_xlabel("Predicted Level")
            ax.set_ylabel("True Level")
            ax.set_title(title)
            for i in range(cm_raw.shape[0]):
                for j in range(cm_raw.shape[1]):
                    val = cm_raw[i, j]
                    pct = 100.0 * cm_norm[i, j]
                    txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                    ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=txt_color, fontsize=7.5 if cm_raw.shape[0] == 8 else 9)

        fig.tight_layout()
        png_p, _ = _save_fig(fig, fig_dir, "fig3_confusion_matrices_verified")
        plt.close(fig)
        saved["fig3"] = str(png_p)

    # --- Fig 4: Zero-Hardcoding Model Leaderboard with ± Std Error Bars ---
    key_order = [
        "length_only_ridge",
        "tfidf_word_char_ridge",
        "feat19_ridge",
        "feat24_ridge",
        "feat24_coral_linear",
        "feat24_corn_linear",
        "lgbm_ordinal_feat24",
        "feat24_plus_len_ridge",
        "xlmr_mse",
        "xlmr_ce",
        "xlmr_corn_cal" if "xlmr_corn_cal" in all_metrics else "xlmr_corn",
        "xlmr_coral",
        "xlmr_coral_cal",
        "rubert_mse",
        "rubert_ce",
        "rubert_corn_cal" if "rubert_corn_cal" in all_metrics else "rubert_corn",
        "rubert_coral",
        "rubert_coral_cal",
        "early_fusion_xlmr_coral_cal" if "early_fusion_xlmr_coral_cal" in all_metrics else "early_fusion_xlmr_coral",
        "early_fusion_rubert_coral_cal" if "early_fusion_rubert_coral_cal" in all_metrics else "early_fusion_rubert_coral",
        "late_fusion_xlmr_coral_cal__feat24_corn" if "late_fusion_xlmr_coral_cal__feat24_corn" in all_metrics else "late_fusion_xlmr_coral__feat24_corn",
        "late_fusion_xlmr_coral_cal__rubert_coral_cal" if "late_fusion_xlmr_coral_cal__rubert_coral_cal" in all_metrics else "late_fusion_xlmr_coral__rubert_coral",
    ]
    pretty_map = {m: p for m, _, p in MODEL_CATALOG}
    present = [m for m in key_order if m in all_metrics]
    if present:
        y_pos = np.arange(len(present))
        q_m = [all_metrics[m]["cv_fold_mean_std"]["qwk"]["mean"] for m in present]
        q_s = [all_metrics[m]["cv_fold_mean_std"]["qwk"]["std"] for m in present]
        mae_m = [all_metrics[m]["cv_fold_mean_std"]["mae"]["mean"] for m in present]
        mae_s = [all_metrics[m]["cv_fold_mean_std"]["mae"]["std"] for m in present]

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, max(4.5, 0.38 * len(present))), sharey=True)
        ax0.barh(y_pos, q_m, xerr=q_s, color="#4c72b0", alpha=0.9, capsize=3)
        ax0.set_yticks(y_pos)
        ax0.set_yticklabels([pretty_map.get(m, m) for m in present])
        ax0.invert_yaxis()
        ax0.set_xlim(0.0, max(qv + qs for qv, qs in zip(q_m, q_s)) + 0.12)
        ax0.set_xlabel("QWK (5-Fold Nested Group CV, Higher is Better)")
        ax0.set_title("(a) Quadratic Weighted Kappa")
        ax0.grid(axis="x", linestyle="--", alpha=0.35)
        for yp, qv, qs in zip(y_pos, q_m, q_s):
            ax0.text(qv + qs + 0.012, yp, f"{qv:.3f}", va="center", fontsize=8)

        ax1.barh(y_pos, mae_m, xerr=mae_s, color="#c44e52", alpha=0.9, capsize=3)
        ax1.set_xlim(0.0, max(mv + ms for mv, ms in zip(mae_m, mae_s)) + 0.14)
        ax1.set_xlabel("MAE (5-Fold Nested Group CV, Lower is Better)")
        ax1.set_title("(b) Mean Absolute Error")
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        for yp, mv, ms in zip(y_pos, mae_m, mae_s):
            ax1.text(mv + ms + 0.012, yp, f"{mv:.3f}", va="center", fontsize=8)

        fig.tight_layout()
        png_p, _ = _save_fig(fig, fig_dir, "fig4_model_leaderboard")
        plt.close(fig)
        saved["fig4"] = str(png_p)

    # --- Fig 5: Mean ± Std Inner-Dev Learning Curves Across 5 Folds ---
    coral_xlmr_k = "xlmr_coral_cal" if "xlmr_coral_cal" in all_metrics else "xlmr_coral"
    coral_rubert_k = "rubert_coral_cal" if "rubert_coral_cal" in all_metrics else "rubert_coral"
    corn_xlmr_k = "xlmr_corn_cal" if "xlmr_corn_cal" in all_metrics else "xlmr_corn"
    deep_curve_models = [m for m in ("xlmr_mse", "xlmr_ce", corn_xlmr_k, coral_xlmr_k, coral_rubert_k) if m in all_metrics]
    if deep_curve_models:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        colors = {
            "xlmr_mse": "#8c8c8c",
            "xlmr_ce": "#4c72b0",
            corn_xlmr_k: "#dd8452",
            coral_xlmr_k: "#c44e52",
            coral_rubert_k: "#55a868",
        }
        for m in deep_curve_models:
            fdiag = all_metrics[m].get("metadata", {}).get("fold_diagnostics", {})
            ep_buckets: Dict[int, List[float]] = collections.defaultdict(list)
            for fd in fdiag.values():
                for row in fd.get("history", []):
                    ep_buckets[int(row["epoch"])].append(float(row["dev_qwk"]))
            if not ep_buckets:
                continue
            eps = sorted(ep_buckets.keys())
            means = np.array([np.mean(ep_buckets[e]) for e in eps])
            stds = np.array([np.std(ep_buckets[e]) for e in eps])
            c = colors.get(m, "#333333")
            ax.plot(eps, means, marker="o", linewidth=2, color=c, label=pretty_map.get(m, m))
            ax.fill_between(eps, means - stds, means + stds, color=c, alpha=0.14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Inner-Dev QWK (5-Fold Mean ± Std)")
        ax.set_title("Transformer Convergence Across 5 Nested Group Folds")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()
        png_p, _ = _save_fig(fig, fig_dir, "fig5_learning_curves")
        plt.close(fig)
        saved["fig5"] = str(png_p)

    return saved
