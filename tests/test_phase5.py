"""Unit and integration tests for Phase 5 (auto-evaluation, bootstrap suite, LaTeX tables, plots)."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from src.eval_utils import save_model_oof_and_metrics
from src.reporting import (
    export_all_latex_tables,
    export_severe_errors_audit,
    load_all_model_metrics,
    run_significance_suite,
)

try:
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _make_synthetic_oof(offset: int = 0) -> list[dict]:
    rows = []
    for i in range(40):
        yt = (i // 2) % 8
        sid = f"STUDENT_{i // 2:04d}"
        eid = f"{sid}_2019_Entrance"
        yp = min(7, max(0, yt + (offset if i % 2 == 0 else 0)))
        rows.append({
            "essay_idx": i,
            "fold": (i // 2) % 5,
            "Student_ID": sid,
            "exam_id": eid,
            "y_true": yt,
            "y_pred_cont": float(yp),
            "y_pred_int": yp,
        })
    return rows


class TestReportingPurePython(unittest.TestCase):
    def test_load_real_local_metrics_and_catch_corrupted_cm(self):
        real_metrics = load_all_model_metrics(Path("results"), verify_cms=True)
        self.assertIn("dummy_mode", real_metrics)
        self.assertIn("length_only_ridge", real_metrics)

        # Tamper with a saved CM in a temp copy -> MUST raise AssertionError
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            (rdir / "metrics").mkdir(parents=True)
            corrupted = json.loads(Path("results/metrics/length_only_ridge.json").read_text(encoding="utf-8"))
            corrupted["pooled_oof_fine_8class"]["confusion_matrix"][0][7] += 50
            (rdir / "metrics" / "length_only_ridge.json").write_text(json.dumps(corrupted), encoding="utf-8")
            with self.assertRaises(AssertionError):
                load_all_model_metrics(rdir, verify_cms=True)

    def test_significance_suite_latex_tables_and_severe_error_privacy(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "results"
            tdir = Path(td) / "tables"
            rdir.mkdir(parents=True)
            # Copy real dataset audit summary so tab_dataset.tex is also tested
            (rdir / "dataset_audit_summary.json").write_text(
                Path("results/dataset_audit_summary.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            save_model_oof_and_metrics("xlmr_coral", _make_synthetic_oof(offset=0), results_dir=rdir)
            save_model_oof_and_metrics("xlmr_ce", _make_synthetic_oof(offset=1), results_dir=rdir)
            save_model_oof_and_metrics("feat24_corn_linear", _make_synthetic_oof(offset=2), results_dir=rdir)

            sig = run_significance_suite(
                rdir,
                pairs=[
                    ("xlmr_coral", "xlmr_ce", "RQ2: XLM-R CORAL vs. Cross-Entropy"),
                    ("xlmr_coral", "feat24_corn_linear", "RQ1: XLM-R CORAL vs. Feature-24 CORN"),
                ],
                n_boot=300,
                seed=42,
            )
            self.assertEqual(len(sig), 2)
            self.assertGreater(sig[0]["qwk_student_cluster_bootstrap"]["delta_a_minus_b"], 0.0)
            self.assertTrue((rdir / "significance_tests.json").exists())

            tables = export_all_latex_tables(rdir, out_dir=tdir, significance_results=sig)
            for key in ("tab_dataset", "tab_feature_baselines", "tab_deep_and_fusion", "tab_granularity", "tab_significance"):
                self.assertIn(key, tables)
                tex = tables[key].read_text(encoding="utf-8")
                self.assertIn("\\toprule", tex)
                self.assertIn("\\bottomrule", tex)
                self.assertNotIn("NaN", tex)

            # Verify severe-error summary is PII-free (no raw text leaked into JSON)
            err = export_severe_errors_audit(
                "feat24_corn_linear",
                results_dir=rdir,
                clean_data_path=Path(td) / "nonexistent.csv",
                private_review_csv=Path(td) / "review.csv",
            )
            self.assertEqual(err["n_severe_errors"], 16)  # classes 0..3 (3x each) + 4..5 (2x each) shifted +2
            raw_json = (rdir / "severe_errors_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("STUDENT_", raw_json)

    def test_all_phase5_and_master_colab_notebooks_valid_json_and_syntax(self):
        nb_paths = [
            "notebooks/07_visualizations/evaluate_and_plot_all.ipynb",
            "notebooks/07_visualizations/visuals_comparing_coral_corn_linreg.ipynb",
            "notebooks/07_visualizations/visuals_coral_corn.ipynb",
            "notebooks/07_visualizations/visuals_vocab_lists_features.ipynb",
            "notebooks/run_all_iteration0_colab.ipynb",
            "notebooks/run_phase5_1_calibrated_coral_colab.ipynb",
        ]
        for p in nb_paths:
            nb = json.loads(Path(p).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 2)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    non_magic = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("!"))
                    ast.parse(non_magic)


@unittest.skipUnless(HAS_MPL, "matplotlib/numpy not installed locally (executed on Colab)")
class TestReportingFiguresMatplotlib(unittest.TestCase):
    def test_generate_figures_smoke(self):
        from src.reporting import generate_all_figures

        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td) / "figs"
            saved = generate_all_figures(Path("results"), fig_dir=fdir)
            self.assertIn("fig1", saved)
            self.assertIn("fig3", saved)
            self.assertTrue((fdir / "fig3_confusion_matrices_verified.pdf").exists())


if __name__ == "__main__":
    unittest.main()
