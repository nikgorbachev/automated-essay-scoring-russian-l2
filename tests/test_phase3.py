"""Unit and integration tests for Phase 3 (deep Transformer engine, decoders, resume cache, notebooks)."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from src.deep_models import (
    DeepTrainConfig,
    VALID_HEADS,
    compute_coral_prior_biases,
    compute_corn_prior_biases,
    decode_head_outputs,
    default_lr_candidates,
    fold_cache_path,
    is_model_complete,
    make_deep_model_name,
    summarize_token_lengths,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestDeepModelsPurePython(unittest.TestCase):
    def test_model_naming_and_config(self):
        self.assertEqual(make_deep_model_name("xlm-roberta-base", "coral"), "xlmr_coral")
        self.assertEqual(make_deep_model_name("DeepPavlov/rubert-base-cased", "corn"), "rubert_corn")
        self.assertEqual(make_deep_model_name("DeepPavlov/rubert-base-cased", "mse", "_no_stubs"), "rubert_mse_no_stubs")

        cfg_coral = DeepTrainConfig(backbone="xlm-roberta-base", head="coral", tune_lr=False)
        self.assertEqual(cfg_coral.lr_candidates, (1e-5,))
        self.assertEqual(cfg_coral.model_name, "xlmr_coral")
        self.assertEqual(cfg_coral.to_dict()["dropout"], 0.1)

        cfg_ce = DeepTrainConfig(backbone="DeepPavlov/rubert-base-cased", head="ce", tune_lr=False)
        self.assertEqual(cfg_ce.lr_candidates, (2e-5,))
        self.assertEqual(default_lr_candidates("coral", tune_lr=True), (1e-5, 2e-5))

        with self.assertRaises(ValueError):
            DeepTrainConfig(backbone="xlm-roberta-base", head="invalid_head")

        # Calibrated CORAL / CORN configuration
        cfg_cal_coral = DeepTrainConfig(backbone="xlm-roberta-base", head="coral", calibrated=True)
        self.assertEqual(cfg_cal_coral.model_name, "xlmr_coral_cal")
        self.assertEqual(cfg_cal_coral.head_weight_lr, 2e-4)
        self.assertEqual(cfg_cal_coral.head_bias_lr, 5e-3)
        self.assertTrue(cfg_cal_coral.init_prior_bias)
        self.assertEqual(cfg_cal_coral.ordinal_decode_mode, "expected_rank")

        cfg_cal_corn = DeepTrainConfig(backbone="DeepPavlov/rubert-base-cased", head="corn", calibrated=True)
        self.assertEqual(cfg_cal_corn.model_name, "rubert_corn_cal")
        self.assertEqual(cfg_cal_corn.ordinal_decode_mode, "threshold_0.5")

    def test_empirical_log_odds_prior_biases_strictly_monotonic(self):
        # Imbalanced distribution mimicking Middlebury ACTFL corpus
        labels = [0] * 15 + [1] * 35 + [2] * 50 + [3] * 240 + [4] * 170 + [5] * 130 + [6] * 75 + [7] * 8
        coral_priors = compute_coral_prior_biases(labels, num_classes=8)
        self.assertEqual(len(coral_priors), 7)
        # Strictly decreasing b_0 > b_1 > ... > b_6
        for i in range(6):
            self.assertGreater(coral_priors[i], coral_priors[i + 1])
        self.assertGreater(coral_priors[0], 3.0)
        self.assertLess(coral_priors[-1], -3.0)

        corn_priors = compute_corn_prior_biases(labels, num_classes=8)
        self.assertEqual(len(corn_priors), 7)
        self.assertGreater(corn_priors[0], 3.0)
        self.assertLess(corn_priors[-1], -1.5)

    def test_decode_all_four_heads(self):
        # 1. MSE: clip below 0 and above 7, round normal values
        cont, ints, extras = decode_head_outputs("mse", [[-0.8], [3.6], [9.2]])
        self.assertEqual(ints, [0, 4, 7])
        self.assertAlmostEqual(cont[1], 3.6)
        self.assertEqual(extras, [{}, {}, {}])

        # 2. CE: softmax probs sum to 1, argmax int, expected value cont
        logits_ce = [[0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0]]
        cont, ints, extras = decode_head_outputs("ce", logits_ce)
        self.assertEqual(ints, [3])
        self.assertAlmostEqual(cont[0], 3.0, places=3)
        self.assertAlmostEqual(sum(extras[0].values()), 1.0, places=5)

        # 3. CORAL: test a boundary case where expected_rank and threshold_0.5 differ!
        # sigmoid(0.1) ~= 0.525 -> all 7 probs > 0.5 (thr05 = 7), sum(probs) ~= 3.675 (expected_rank = 4)
        logits_coral = [[0.1] * 7, [5.0, 5.0, -5.0, -5.0, -5.0, -5.0, -5.0]]
        cont, ints, extras = decode_head_outputs("coral", logits_coral)
        self.assertEqual(ints, [4, 2])
        self.assertEqual(extras[0]["y_pred_int_thr05"], 7)
        self.assertEqual(extras[1]["y_pred_int_thr05"], 2)
        self.assertIn("logit_0", extras[0])
        self.assertIn("logit_6", extras[0])

        # 4. CORN: chain rule cumulative probs
        logits_corn = [[5.0, 5.0, 5.0, -5.0, -5.0, -5.0, -5.0]]
        cont, ints, extras = decode_head_outputs("corn", logits_corn)
        self.assertEqual(ints, [3])
        self.assertEqual(extras[0]["y_pred_int_thr05"], 3)
        self.assertAlmostEqual(cont[0], 3.0, places=1)

    def test_summarize_token_lengths(self):
        lengths = [100, 200, 300, 512, 600, 700]
        labels = [0, 1, 3, 4, 5, 6]
        stats = summarize_token_lengths(lengths, labels, max_len=512)
        self.assertEqual(stats["n"], 6)
        self.assertEqual(stats["n_over_max_len"], 2)
        self.assertAlmostEqual(stats["pct_over_max_len"], 33.33, places=2)
        self.assertEqual(stats["per_class"]["5"]["n_over_max_len"], 1)
        self.assertEqual(stats["per_class"]["0"]["n_over_max_len"], 0)

    def test_resume_cache_and_completion_check(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            self.assertFalse(is_model_complete(rdir, "xlmr_coral"))
            (rdir / "metrics").mkdir(parents=True)
            (rdir / "oof").mkdir(parents=True)
            (rdir / "oof_dev").mkdir(parents=True)
            (rdir / "metrics" / "xlmr_coral.json").write_text("{}", encoding="utf-8")
            (rdir / "oof" / "xlmr_coral.csv").write_text("a\n1\n", encoding="utf-8")
            self.assertFalse(is_model_complete(rdir, "xlmr_coral"))
            (rdir / "oof_dev" / "xlmr_coral_dev.csv").write_text("a\n1\n", encoding="utf-8")
            self.assertTrue(is_model_complete(rdir, "xlmr_coral"))
            self.assertEqual(fold_cache_path(rdir, "xlmr_coral", 2), rdir / "tmp_folds" / "xlmr_coral_fold_2.json")

    def test_all_phase3_notebooks_valid_json_and_python_syntax(self):
        nb_paths = [
            "notebooks/05_deep_models/xlmr_lin_reg.ipynb",
            "notebooks/05_deep_models/xlmr_cross_entropy.ipynb",
            "notebooks/05_deep_models/xlmr_coral.ipynb",
            "notebooks/05_deep_models/xlmr_corn.ipynb",
            "notebooks/05_deep_models/rubert_all_heads.ipynb",
            "notebooks/05_deep_models/run_all_phase3_colab.ipynb",
        ]
        for p in nb_paths:
            nb = json.loads(Path(p).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 3)
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    # Parse non-magic code cells with AST to guarantee zero syntax typos
                    non_magic = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("!"))
                    ast.parse(non_magic)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local stdlib environment (executed on Colab)")
class TestDeepModelsPyTorch(unittest.TestCase):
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

    def test_all_heads_forward_backward_and_batch_size_one(self):
        from src.deep_models import build_ordinal_transformer

        for head in VALID_HEADS:
            model = build_ordinal_transformer("mock", head=head, num_classes=8, dropout=0.1, encoder_override=self._make_mock_encoder())
            # Standard batch
            ids = torch.randint(0, 32, (4, 10))
            mask = torch.ones_like(ids)
            labels = torch.tensor([0, 3, 5, 7], dtype=torch.long)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            self.assertIsNotNone(out["loss"])
            self.assertFalse(torch.isnan(out["loss"]).item())
            out["loss"].backward()

            # Batch size 1 + low label (tests CORN empty high-rank mask & MSE squeeze(-1))
            model.zero_grad()
            ids1 = torch.randint(0, 32, (1, 10))
            mask1 = torch.ones_like(ids1)
            lbl1 = torch.tensor([0], dtype=torch.long)
            out1 = model(input_ids=ids1, attention_mask=mask1, labels=lbl1)
            self.assertFalse(torch.isnan(out1["loss"]).item())
            out1["loss"].backward()

    def test_coral_bias_state_dict_roundtrip_and_corruption_guard(self):
        from src.deep_models import build_ordinal_transformer, verify_state_dict_roundtrip

        m1 = build_ordinal_transformer("mock", head="coral", num_classes=8, encoder_override=self._make_mock_encoder())
        with torch.no_grad():
            m1.head.coral_bias.copy_(torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]))

        saved = {k: v.detach().cpu().clone() for k, v in m1.state_dict().items()}
        m2 = build_ordinal_transformer("mock", head="coral", num_classes=8, encoder_override=self._make_mock_encoder())
        m2.load_state_dict(saved, strict=True)
        verify_state_dict_roundtrip(m2, saved)

        # Simulate Figure 7.7 zeroed coral_bias bug -> guard MUST catch it!
        with torch.no_grad():
            m2.head.coral_bias.zero_()
        with self.assertRaises(AssertionError):
            verify_state_dict_roundtrip(m2, saved)

    def test_calibrated_prior_bias_init_and_differential_optimizer(self):
        from src.deep_models import (
            apply_prior_bias_init,
            build_differential_optimizer,
            build_ordinal_transformer,
        )

        labels = [0, 1, 2, 3, 3, 3, 4, 4, 5, 6, 7]
        m = build_ordinal_transformer("mock", head="coral", num_classes=8, encoder_override=self._make_mock_encoder())
        priors = apply_prior_bias_init(m, "coral", labels, num_classes=8)
        self.assertIsNotNone(priors)
        self.assertAlmostEqual(float(m.head.coral_bias[0].item()), priors[0], places=4)

        opt = build_differential_optimizer(m, backbone_lr=1e-5, weight_decay=0.01, head_weight_lr=2e-4, head_bias_lr=5e-3)
        lrs = {g["lr"]: g["weight_decay"] for g in opt.param_groups}
        self.assertIn(1e-5, lrs)
        self.assertIn(2e-4, lrs)
        self.assertIn(5e-3, lrs)
        self.assertEqual(lrs[5e-3], 0.0)  # zero weight decay on coral_bias!


if __name__ == "__main__":
    unittest.main()
