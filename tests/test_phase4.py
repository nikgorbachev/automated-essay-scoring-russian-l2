"""Unit and integration tests for Phase 4 (unconfounded Early Fusion & leak-free Late Fusion)."""

from __future__ import annotations

import ast
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.fusion import (
    EarlyFusionConfig,
    run_late_fusion_from_saved_oof,
    select_best_model_by_dev_qwk,
    standardize_feature_splits,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class TestFusionPurePython(unittest.TestCase):
    def test_early_fusion_config_and_naming(self):
        c1 = EarlyFusionConfig(backbone="xlm-roberta-base", tune_lr=False)
        self.assertEqual(c1.model_name, "early_fusion_xlmr_coral")
        self.assertEqual(c1.lr_candidates, (1e-5,))
        self.assertEqual(len(c1.feature_cols), 24)

        c2 = EarlyFusionConfig(backbone="DeepPavlov/rubert-base-cased", tune_lr=True)
        self.assertEqual(c2.model_name, "early_fusion_rubert_coral")
        self.assertEqual(c2.lr_candidates, (1e-5, 2e-5))
        self.assertEqual(c2.to_dict()["model_name"], "early_fusion_rubert_coral")

    def test_standardize_feature_splits_handles_constant_smog_and_no_leakage(self):
        tr = [{"f1": 10.0, "smog": 3.12}, {"f1": 20.0, "smog": 3.12}]
        dev = [{"f1": 30.0, "smog": 3.12}]
        te = [{"f1": 0.0, "smog": 3.12}]
        x_tr, x_dev, x_te = standardize_feature_splits(tr, dev, te, ["f1", "smog"])
        # Train mean=15, std=5 -> tr=[-1, +1], dev=[+3], te=[-3]; constant smog -> 0.0 (no NaN!)
        self.assertAlmostEqual(x_tr[0][0], -1.0)
        self.assertAlmostEqual(x_tr[1][0], 1.0)
        self.assertAlmostEqual(x_dev[0][0], 3.0)
        self.assertAlmostEqual(x_te[0][0], -3.0)
        for mat in (x_tr, x_dev, x_te):
            for row in mat:
                self.assertEqual(row[1], 0.0)
                self.assertTrue(all(math.isfinite(v) for v in row))

    def test_late_fusion_selects_alpha_strictly_on_inner_dev_and_blends_outer_test(self):
        # Construct 5 folds where Model A over-predicts by +1.0 and Model B under-predicts by -1.0,
        # so the exact 50/50 blend (alpha = 0.5) recovers y_true perfectly on both inner_dev and outer_test!
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            dev_a, dev_b, te_a, te_b = [], [], [], []
            idx = 0
            for fold in range(5):
                for j in range(16):
                    yt = (j // 2) % 8
                    sid = f"STUDENT_D{fold}_{j // 2}"
                    eid = f"{sid}_2019_Entrance"
                    dev_a.append({
                        "essay_idx": idx, "fold": fold, "Student_ID": sid, "exam_id": eid,
                        "y_true": yt, "y_pred_cont": float(yt + 1.0), "y_pred_int": min(7, yt + 1),
                    })
                    dev_b.append({
                        "essay_idx": idx, "fold": fold, "Student_ID": sid, "exam_id": eid,
                        "y_true": yt, "y_pred_cont": float(yt - 1.0), "y_pred_int": max(0, yt - 1),
                    })
                    idx += 1
                for j in range(16):
                    yt = (j // 2) % 8
                    sid = f"STUDENT_T{fold}_{j // 2}"
                    eid = f"{sid}_2019_Exit"
                    te_a.append({
                        "essay_idx": idx, "fold": fold, "Student_ID": sid, "exam_id": eid,
                        "y_true": yt, "y_pred_cont": float(yt + 1.0), "y_pred_int": min(7, yt + 1),
                    })
                    te_b.append({
                        "essay_idx": idx, "fold": fold, "Student_ID": sid, "exam_id": eid,
                        "y_true": yt, "y_pred_cont": float(yt - 1.0), "y_pred_int": max(0, yt - 1),
                    })
                    idx += 1

            _write_rows_csv(rdir / "oof_dev" / "model_a_dev.csv", dev_a)
            _write_rows_csv(rdir / "oof_dev" / "model_b_dev.csv", dev_b)
            _write_rows_csv(rdir / "oof" / "model_a.csv", te_a)
            _write_rows_csv(rdir / "oof" / "model_b.csv", te_b)

            # Check best-model-by-dev selector
            best_m, best_q = select_best_model_by_dev_qwk(["model_a", "model_b"], results_dir=rdir)
            self.assertIn(best_m, ("model_a", "model_b"))
            self.assertGreater(best_q, 0.5)

            res = run_late_fusion_from_saved_oof("model_a", "model_b", results_dir=rdir, n_boot=300, seed=42)
            self.assertAlmostEqual(res["metadata"]["alpha_mean_std"]["mean"], 0.5, places=2)
            self.assertEqual(res["pooled_oof_fine_8class"]["qwk"], 1.0)
            self.assertEqual(res["pooled_oof_fine_8class"]["mae"], 0.0)
            self.assertEqual(res["exam_level_oof"]["fine_8class"]["qwk"], 1.0)
            self.assertLess(res["metadata"]["bootstrap_vs_model_a_qwk_student_cluster"]["p_value_two_sided"], 0.05)
            self.assertTrue((rdir / "oof" / "late_fusion_model_a__model_b.csv").exists())
            self.assertTrue((rdir / "oof_dev" / "late_fusion_model_a__model_b_dev.csv").exists())
            self.assertTrue((rdir / "metrics" / "late_fusion_model_a__model_b.json").exists())

    def test_all_phase4_notebooks_valid_json_and_python_syntax(self):
        nb_paths = [
            "notebooks/06_fusion/early_fusion_coral_coral.ipynb",
            "notebooks/06_fusion/late_fusion_coral_corn.ipynb",
            "notebooks/06_fusion/run_all_phase4_colab.ipynb",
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


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local stdlib environment (executed on Colab)")
class TestFusionPyTorch(unittest.TestCase):
    def _make_mock_encoder(self, hidden_size: int = 16):
        class _Cfg:
            pass

        class _Out:
            def __init__(self, h):
                self.last_hidden_state = h

        class _MockEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = _Cfg()
                self.config.hidden_size = hidden_size
                self.emb = nn.Embedding(32, hidden_size)

            def forward(self, input_ids, attention_mask=None):
                return _Out(self.emb(input_ids))

        return _MockEncoder()

    def test_early_fusion_forward_backward_and_coral_bias_guard(self):
        from src.deep_models import verify_state_dict_roundtrip
        from src.fusion import build_early_fusion_model

        m = build_early_fusion_model("mock", num_extra_features=24, num_classes=8, dropout=0.1, encoder_override=self._make_mock_encoder(16))
        ids = torch.randint(0, 32, (4, 10))
        mask = torch.ones_like(ids)
        ef = torch.randn(4, 24)
        labels = torch.tensor([0, 3, 5, 7], dtype=torch.long)

        out = m(ids, mask, ef, labels)
        self.assertEqual(tuple(out["logits"].shape), (4, 7))
        self.assertFalse(torch.isnan(out["loss"]).item())
        out["loss"].backward()

        # Verify coral_bias roundtrip & corruption detection
        with torch.no_grad():
            m.head.coral_bias.copy_(torch.tensor([2.5, 1.5, 0.5, 0.0, -0.5, -1.5, -2.5]))
        saved = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m2 = build_early_fusion_model("mock", num_extra_features=24, num_classes=8, dropout=0.1, encoder_override=self._make_mock_encoder(16))
        m2.load_state_dict(saved, strict=True)
        verify_state_dict_roundtrip(m2, saved)
        with torch.no_grad():
            m2.head.coral_bias.zero_()
        with self.assertRaises(AssertionError):
            verify_state_dict_roundtrip(m2, saved)


if __name__ == "__main__":
    unittest.main()
