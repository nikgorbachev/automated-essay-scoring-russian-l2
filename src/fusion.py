"""Unconfounded Early Fusion & Leak-Free Late Fusion for Russian L2 AES (Phase 4).

Fixes the two verified RQ3 bugs from the original thesis notebooks (`06_fusion/`):
1. Early Fusion (`early_fusion_coral_coral.ipynb`):
   - Replaces custom `BCE(..., reduction='sum')` (8x gradient scaling bug) with the EXACT
     batch-mean `CoralLoss` used by standalone `xlmr_coral` / `rubert_coral` in Phase 3.
   - Applies explicit `Dropout(0.1)` to the `[CLS]` embedding before concatenation, fits
     Z-score standardization strictly on `inner_train` (handling constant `smog` safely),
     early-stops strictly on `inner_dev` QWK, verifies `coral_bias` state_dict roundtrip,
     and supports Colab fold-level resume.
2. Late Fusion (`late_fusion_coral_corn.ipynb`):
   - Zero re-training: loads the exact saved `results/oof_dev/<model>_dev.csv` and
     `results/oof/<model>.csv` of the standalone best Deep CORAL model and best Feature
     model (fixing the bug that re-trained a weaker `lr=2e-5` Deep CORAL model).
   - Grid-searches blend weight `alpha in [0, 1]` strictly on each fold's `inner_dev`
     predictions (maximizing QWK, tie-breaking by lowest MAE), then applies `alpha_f*`
     to fold f's untouched `outer_test` predictions.
   - Runs paired & student-cluster bootstrap significance tests vs. standalone Deep model.
"""

from __future__ import annotations

import collections
import csv
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.deep_models import (
    BACKBONE_ALIASES,
    _seed_everything,
    apply_prior_bias_init,
    build_differential_optimizer,
    decode_head_outputs,
    fold_cache_path,
    is_model_complete,
    verify_state_dict_roundtrip,
)
from src.eval_utils import (
    NUM_CLASSES,
    clip_round_predictions,
    compute_metrics,
    paired_bootstrap_test,
    quadratic_weighted_kappa,
    save_model_oof_and_metrics,
)
from src.features import EXTENDED_24_FEATURES
from src.tabular_models import _make_oof_row, _save_dev_predictions


@dataclasses.dataclass
class EarlyFusionConfig:
    """Reproducible configuration for Early Fusion (Transformer [CLS] + 24 Features + CORAL)."""

    backbone: str = "xlm-roberta-base"
    feature_cols: Tuple[str, ...] = tuple(EXTENDED_24_FEATURES)
    num_classes: int = NUM_CLASSES
    max_len: int = 512
    batch_size: int = 8
    eval_batch_size: int = 16
    epochs: int = 6
    patience: int = 3
    dropout: float = 0.1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    tune_lr: bool = False
    lr_candidates: Optional[Tuple[float, ...]] = None
    calibrated: bool = False
    head_weight_lr: Optional[float] = None
    head_bias_lr: Optional[float] = None
    init_prior_bias: Optional[bool] = None
    seed: int = 42
    n_splits: int = 5
    use_amp: bool = True
    exclude_stubs: bool = False

    def __post_init__(self) -> None:
        if self.lr_candidates is None:
            self.lr_candidates = (1e-5, 2e-5) if self.tune_lr else (1e-5,)
        if self.calibrated:
            if self.head_weight_lr is None:
                self.head_weight_lr = 2e-4
            if self.head_bias_lr is None:
                self.head_bias_lr = 5e-3
            if self.init_prior_bias is None:
                self.init_prior_bias = True
        else:
            if self.init_prior_bias is None:
                self.init_prior_bias = False

    @property
    def model_name(self) -> str:
        alias = BACKBONE_ALIASES.get(
            self.backbone,
            self.backbone.split("/")[-1].lower().replace("-", "_"),
        )
        cal_suf = "_cal" if self.calibrated else ""
        stub_suf = "_no_stubs" if self.exclude_stubs else ""
        return f"early_fusion_{alias}_coral{cal_suf}{stub_suf}"

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["feature_cols"] = list(self.feature_cols)
        d["lr_candidates"] = list(self.lr_candidates) if self.lr_candidates else []
        d["model_name"] = self.model_name
        return d


def standardize_feature_splits(
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    feature_cols: Sequence[str],
) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
    """Fit Z-score scaler strictly on `train_rows`, transform train/dev/test safely.

    Near-constant features (e.g., degenerate `smog`) get std=1.0 so standardized values
    remain finite 0.0 instead of NaN/Inf.
    """
    n = len(train_rows)
    if n == 0:
        raise ValueError("Empty train_rows for standardization.")
    d = len(feature_cols)

    raw_tr = [[float(r[c]) for c in feature_cols] for r in train_rows]
    raw_dev = [[float(r[c]) for c in feature_cols] for r in dev_rows]
    raw_te = [[float(r[c]) for c in feature_cols] for r in test_rows]

    means = [sum(row[j] for row in raw_tr) / n for j in range(d)]
    stds: List[float] = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in raw_tr) / n
        sd = math.sqrt(var)
        stds.append(sd if sd > 1e-8 else 1.0)

    def _transform(mat: List[List[float]]) -> List[List[float]]:
        return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in mat]

    return _transform(raw_tr), _transform(raw_dev), _transform(raw_te)


def load_merged_text_and_features(
    splits_path: Path,
    text_path: Path,
    features_path: Path,
    exclude_stubs: bool = False,
) -> List[Dict[str, Any]]:
    """Join splits, cleaned essay texts, and 24-feature table 1-to-1 on `essay_idx`."""
    with splits_path.open("r", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    with text_path.open("r", encoding="utf-8") as f:
        text_by_idx = {int(r["essay_idx"]): r for r in csv.DictReader(f)}
    with features_path.open("r", encoding="utf-8") as f:
        feat_by_idx = {int(r["essay_idx"]): r for r in csv.DictReader(f)}

    merged: List[Dict[str, Any]] = []
    for sr in split_rows:
        idx = int(sr["essay_idx"])
        if exclude_stubs and int(sr["is_stub"]) == 1:
            continue
        if idx not in text_by_idx or idx not in feat_by_idx:
            raise KeyError(f"essay_idx={idx} missing from text or features table")
        row = {**feat_by_idx[idx], **text_by_idx[idx], **sr}
        row["essay_idx"] = idx
        row["label"] = int(sr["label"])
        row["outer_fold"] = int(sr["outer_fold"])
        merged.append(row)
    return merged


# ---------------------------------------------------------------------------
# 1. Early Fusion (PyTorch: Transformer [CLS] ⊕ Z-scored 24 Features -> CORAL)
# ---------------------------------------------------------------------------
def build_early_fusion_model(
    backbone: str,
    num_extra_features: int,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.1,
    encoder_override: Any = None,
):
    """Build Early Fusion model with matched Dropout(0.1) and exact batch-mean CoralLoss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CoralHead(nn.Module):
        def __init__(self, in_features: int, n_classes: int) -> None:
            super().__init__()
            self.fc = nn.Linear(in_features, 1, bias=False)
            self.coral_bias = nn.Parameter(torch.zeros(n_classes - 1, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x) + self.coral_bias

    class EarlyFusionCoralModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if encoder_override is not None:
                self.encoder = encoder_override
                hidden_size = int(encoder_override.config.hidden_size)
            else:
                from transformers import AutoModel

                self.encoder = AutoModel.from_pretrained(backbone)
                hidden_size = int(self.encoder.config.hidden_size)

            self.num_classes = num_classes
            self.num_extra_features = num_extra_features
            self.dropout = nn.Dropout(dropout)
            self.head = CoralHead(hidden_size + num_extra_features, num_classes)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            extra_features: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
        ) -> Dict[str, Any]:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            cls_emb = self.dropout(outputs.last_hidden_state[:, 0, :])
            combined = torch.cat((cls_emb, extra_features.to(cls_emb.dtype)), dim=1)
            logits = self.head(combined)

            loss = None
            if labels is not None:
                # Exact batch-mean CoralLoss (matches standalone Deep CORAL bit-for-bit!)
                levels = torch.arange(self.num_classes - 1, device=logits.device).unsqueeze(0)
                targets = (labels.long().unsqueeze(1) > levels).float()
                loss = F.binary_cross_entropy_with_logits(
                    logits.float(), targets, reduction="none"
                ).sum(dim=1).mean()
            return {"loss": loss, "logits": logits}

    return EarlyFusionCoralModel()


def _make_fusion_dataloader(
    records: Sequence[Dict[str, Any]],
    feats_scaled: Sequence[Sequence[float]],
    tokenizer: Any,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
):
    import torch
    from torch.utils.data import DataLoader, Dataset

    texts = [r["text"] for r in records]
    labels = [int(r["label"]) for r in records]
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    feats_t = torch.tensor(feats_scaled, dtype=torch.float32)

    class FusionDataset(Dataset):
        def __len__(self) -> int:
            return len(labels)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            return {
                "input_ids": enc["input_ids"][idx],
                "attention_mask": enc["attention_mask"][idx],
                "extra_features": feats_t[idx],
                "labels": torch.tensor(labels[idx], dtype=torch.long),
            }

    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        FusionDataset(),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def _predict_fusion_loader(model: Any, loader: Any, device: Any) -> List[List[float]]:
    import torch

    model.eval()
    all_logits: List[List[float]] = []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                extra_features=batch["extra_features"].to(device),
            )
            all_logits.extend(out["logits"].detach().float().cpu().tolist())
    return all_logits


def run_early_fusion_cv(
    cfg: EarlyFusionConfig,
    splits_path: Path = Path("data/processed/splits_5fold_group.csv"),
    text_path: Path = Path("data/processed/training_data_clean.csv"),
    features_path: Path = Path("data/processed/features_24_clean.csv"),
    results_dir: Path = Path("results"),
    skip_if_exists: bool = True,
) -> Dict[str, Any]:
    """Run strict nested 5-fold group CV for Early Fusion (Transformer + 24 Features + CORAL)."""
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    model_name = cfg.model_name
    if skip_if_exists and is_model_complete(results_dir, model_name):
        print(f"[SKIP] {model_name} already completed -> loading metrics JSON.")
        return json.loads((results_dir / "metrics" / f"{model_name}.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running {model_name} ({cfg.backbone} + {len(cfg.feature_cols)} feats + CORAL) on {device} ===")

    rows = load_merged_text_and_features(splits_path, text_path, features_path, exclude_stubs=cfg.exclude_stubs)
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)

    all_dev_rows: List[Dict[str, Any]] = []
    all_test_rows: List[Dict[str, Any]] = []
    fold_diagnostics: Dict[str, Any] = {}

    for fold in range(cfg.n_splits):
        cache_file = fold_cache_path(results_dir, model_name, fold)
        if skip_if_exists and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            all_dev_rows.extend(cached["dev_rows"])
            all_test_rows.extend(cached["test_rows"])
            fold_diagnostics[f"fold_{fold}"] = cached["fold_meta"]
            print(f"  [RESUME] Loaded cached Fold {fold} ({cached['fold_meta']['test_qwk']:.4f} QWK)")
            continue

        role_col = f"role_fold_{fold}"
        tr_rows = [r for r in rows if r[role_col] == "inner_train"]
        dev_rows = [r for r in rows if r[role_col] == "inner_dev"]
        te_rows = [r for r in rows if r[role_col] == "test"]
        tr_labels = [int(r["label"]) for r in tr_rows]
        dev_labels = [int(r["label"]) for r in dev_rows]
        te_labels = [int(r["label"]) for r in te_rows]

        x_tr, x_dev, x_te = standardize_feature_splits(tr_rows, dev_rows, te_rows, cfg.feature_cols)
        train_loader = _make_fusion_dataloader(tr_rows, x_tr, tokenizer, cfg.max_len, cfg.batch_size, True, cfg.seed + fold)
        dev_loader = _make_fusion_dataloader(dev_rows, x_dev, tokenizer, cfg.max_len, cfg.eval_batch_size, False, cfg.seed)
        te_loader = _make_fusion_dataloader(te_rows, x_te, tokenizer, cfg.max_len, cfg.eval_batch_size, False, cfg.seed)

        best_lr = (cfg.lr_candidates or (1e-5,))[0]
        best_dev_qwk = -1e9
        best_epoch = 0
        best_state: Optional[Dict[str, Any]] = None
        best_history: List[Dict[str, float]] = []
        best_init_priors: Optional[List[float]] = None

        use_amp = bool(cfg.use_amp and device.type == "cuda")

        for lr_idx, lr in enumerate(cfg.lr_candidates or (1e-5,)):
            _seed_everything(cfg.seed + fold * 10 + lr_idx)
            model = build_early_fusion_model(
                backbone=cfg.backbone,
                num_extra_features=len(cfg.feature_cols),
                num_classes=cfg.num_classes,
                dropout=cfg.dropout,
            ).to(device)
            init_priors = (
                apply_prior_bias_init(model, "coral", tr_labels, num_classes=cfg.num_classes)
                if cfg.init_prior_bias
                else None
            )
            optimizer = build_differential_optimizer(
                model,
                backbone_lr=lr,
                weight_decay=cfg.weight_decay,
                head_weight_lr=cfg.head_weight_lr,
                head_bias_lr=cfg.head_bias_lr,
            )
            total_steps = max(len(train_loader) * cfg.epochs, 1)
            warmup_steps = int(round(total_steps * cfg.warmup_ratio))
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
            scaler = (
                torch.amp.GradScaler("cuda", enabled=use_amp)
                if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
                else torch.cuda.amp.GradScaler(enabled=use_amp)
            )

            run_best_qwk = -1e9
            run_best_ep = 0
            run_best_state: Optional[Dict[str, Any]] = None
            stale = 0
            hist: List[Dict[str, float]] = []

            for epoch in range(1, cfg.epochs + 1):
                model.train()
                total_loss = 0.0
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    ids = batch["input_ids"].to(device)
                    mask = batch["attention_mask"].to(device)
                    ef = batch["extra_features"].to(device)
                    lbl = batch["labels"].to(device)

                    if use_amp:
                        with torch.amp.autocast("cuda", enabled=True):
                            loss = model(ids, mask, ef, lbl)["loss"]
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss = model(ids, mask, ef, lbl)["loss"]
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        optimizer.step()
                    scheduler.step()
                    total_loss += float(loss.detach().cpu().item())

                dev_raw = _predict_fusion_loader(model, dev_loader, device)
                _, dev_int, _ = decode_head_outputs("coral", dev_raw, num_classes=cfg.num_classes)
                dm = compute_metrics(dev_labels, dev_int, num_classes=cfg.num_classes)
                hist.append({
                    "epoch": epoch,
                    "train_loss": round(total_loss / max(len(train_loader), 1), 5),
                    "dev_qwk": dm["qwk"],
                    "dev_mae": dm["mae"],
                    "dev_acc": dm["accuracy"],
                })
                if dm["qwk"] > run_best_qwk + 1e-5:
                    run_best_qwk = dm["qwk"]
                    run_best_ep = epoch
                    run_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= cfg.patience:
                        break

            if run_best_qwk > best_dev_qwk:
                best_dev_qwk = run_best_qwk
                best_lr = lr
                best_epoch = run_best_ep
                best_state = run_best_state
                best_history = hist
                best_init_priors = init_priors

            del model, optimizer, scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        eval_model = build_early_fusion_model(
            backbone=cfg.backbone,
            num_extra_features=len(cfg.feature_cols),
            num_classes=cfg.num_classes,
            dropout=cfg.dropout,
        ).to(device)
        assert best_state is not None
        eval_model.load_state_dict(best_state, strict=True)
        verify_state_dict_roundtrip(eval_model, best_state)

        dev_raw = _predict_fusion_loader(eval_model, dev_loader, device)
        te_raw = _predict_fusion_loader(eval_model, te_loader, device)
        coral_biases = eval_model.head.coral_bias.detach().cpu().tolist()
        del eval_model, best_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dev_cont, dev_int, dev_extra = decode_head_outputs("coral", dev_raw, num_classes=cfg.num_classes)
        te_cont, te_int, te_extra = decode_head_outputs("coral", te_raw, num_classes=cfg.num_classes)

        fold_dev_records = [
            {**_make_oof_row(r, fold, pc, pi), **ex}
            for r, pc, pi, ex in zip(dev_rows, dev_cont, dev_int, dev_extra)
        ]
        fold_test_records = [
            {**_make_oof_row(r, fold, pc, pi), **ex}
            for r, pc, pi, ex in zip(te_rows, te_cont, te_int, te_extra)
        ]

        te_m = compute_metrics(te_labels, te_int, num_classes=cfg.num_classes)
        fold_meta = {
            "chosen_lr": best_lr,
            "best_epoch": best_epoch,
            "inner_dev_qwk": round(best_dev_qwk, 6),
            "test_qwk": te_m["qwk"],
            "test_mae": te_m["mae"],
            "test_rmse": te_m["rmse"],
            "test_acc": te_m["accuracy"],
            "learned_coral_biases": [round(b, 6) for b in coral_biases],
            "history": best_history,
        }
        if best_init_priors is not None:
            fold_meta["initial_prior_biases"] = [round(b, 6) for b in best_init_priors]
        print(f"  Fold {fold} (lr={best_lr:.0e}, ep={best_epoch}) | DevQWK={best_dev_qwk:.4f} | TestQWK={te_m['qwk']:.4f} | TestMAE={te_m['mae']:.4f}")

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"dev_rows": fold_dev_records, "test_rows": fold_test_records, "fold_meta": fold_meta}, indent=2),
            encoding="utf-8",
        )
        all_dev_rows.extend(fold_dev_records)
        all_test_rows.extend(fold_test_records)
        fold_diagnostics[f"fold_{fold}"] = fold_meta

    y_all = [int(r["y_true"]) for r in all_test_rows]
    p_thr05 = [int(r["y_pred_int_thr05"]) for r in all_test_rows]
    metadata = {
        "family": "early_fusion",
        "config": cfg.to_dict(),
        "fold_diagnostics": fold_diagnostics,
        "threshold_0_5_ablation_pooled_oof": compute_metrics(y_all, p_thr05, num_classes=cfg.num_classes),
    }

    _save_dev_predictions(model_name, all_dev_rows, results_dir)
    return save_model_oof_and_metrics(model_name, all_test_rows, results_dir=results_dir, metadata=metadata)


# ---------------------------------------------------------------------------
# 2. Pure-Python Leak-Free Late Fusion on Saved `oof_dev` & `oof` Predictions
# ---------------------------------------------------------------------------
def _load_oof_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing saved OOF predictions file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _index_oof_by_fold_and_id(rows: Sequence[Dict[str, Any]]) -> Dict[int, Dict[int, Dict[str, Any]]]:
    indexed: Dict[int, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows:
        fold = int(r["fold"])
        idx = int(r["essay_idx"])
        indexed[fold][idx] = r
    return indexed


def select_best_model_by_dev_qwk(
    candidate_models: Sequence[str],
    results_dir: Path = Path("results"),
) -> Tuple[str, float]:
    """Select the highest-QWK model among candidates strictly on `results/oof_dev/` (zero test peeking)."""
    best_name = ""
    best_qwk = -1e9
    for name in candidate_models:
        dev_path = results_dir / "oof_dev" / f"{name}_dev.csv"
        if not dev_path.exists():
            continue
        rows = _load_oof_csv(dev_path)
        yt = [int(r["y_true"]) for r in rows]
        yp = [int(r["y_pred_int"]) for r in rows]
        q = quadratic_weighted_kappa(yt, yp)
        if q > best_qwk:
            best_qwk = q
            best_name = name
    if not best_name:
        raise FileNotFoundError(f"None of candidate models found in {results_dir / 'oof_dev'}: {candidate_models}")
    return best_name, round(best_qwk, 6)


def run_late_fusion_from_saved_oof(
    model_a: str,
    model_b: str,
    results_dir: Path = Path("results"),
    fusion_name: Optional[str] = None,
    alpha_steps: int = 21,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Leak-free Late Fusion blending saved continuous predictions: alpha * A + (1 - alpha) * B.

    For each outer fold f:
    1. Tunes alpha in linspace(0, 1, alpha_steps) STRICTLY on fold f's `inner_dev` predictions
       (maximizing QWK, tie-breaking by lowest MAE, then preferring higher alpha / model_a).
    2. Applies alpha_f* to fold f's untouched `outer_test` predictions.
    3. Saves verified `results/oof/`, `results/oof_dev/`, and `results/metrics/` including
       paired & student-cluster bootstrap significance tests vs. standalone `model_a`.
    """
    if fusion_name is None:
        fusion_name = f"late_fusion_{model_a}__{model_b}"

    dev_a = _index_oof_by_fold_and_id(_load_oof_csv(results_dir / "oof_dev" / f"{model_a}_dev.csv"))
    dev_b = _index_oof_by_fold_and_id(_load_oof_csv(results_dir / "oof_dev" / f"{model_b}_dev.csv"))
    te_a = _index_oof_by_fold_and_id(_load_oof_csv(results_dir / "oof" / f"{model_a}.csv"))
    te_b = _index_oof_by_fold_and_id(_load_oof_csv(results_dir / "oof" / f"{model_b}.csv"))

    folds = sorted(te_a.keys())
    assert folds == sorted(te_b.keys()) == sorted(dev_a.keys()) == sorted(dev_b.keys()), (
        f"Fold mismatch between {model_a} and {model_b}"
    )

    alpha_grid = [round(i / (alpha_steps - 1), 4) for i in range(alpha_steps)]
    all_dev_rows: List[Dict[str, Any]] = []
    all_test_rows: List[Dict[str, Any]] = []
    chosen_alphas: Dict[str, float] = {}
    fold_dev_summary: Dict[str, Any] = {}

    standalone_a_test_ints: List[int] = []
    standalone_b_test_ints: List[int] = []

    for fold in folds:
        dev_ids = sorted(dev_a[fold].keys())
        te_ids = sorted(te_a[fold].keys())
        assert dev_ids == sorted(dev_b[fold].keys()), f"Fold {fold} inner_dev essay_idx mismatch"
        assert te_ids == sorted(te_b[fold].keys()), f"Fold {fold} outer_test essay_idx mismatch"

        # Verify strict label & Student_ID alignment
        for i in dev_ids:
            assert int(dev_a[fold][i]["y_true"]) == int(dev_b[fold][i]["y_true"])
            assert dev_a[fold][i]["Student_ID"] == dev_b[fold][i]["Student_ID"]
        for i in te_ids:
            assert int(te_a[fold][i]["y_true"]) == int(te_b[fold][i]["y_true"])
            assert te_a[fold][i]["Student_ID"] == te_b[fold][i]["Student_ID"]

        y_dev = [int(dev_a[fold][i]["y_true"]) for i in dev_ids]
        pa_dev = [float(dev_a[fold][i]["y_pred_cont"]) for i in dev_ids]
        pb_dev = [float(dev_b[fold][i]["y_pred_cont"]) for i in dev_ids]

        # Grid-search alpha strictly on inner_dev
        best_alpha = 1.0
        best_key = (-1e9, -1e9, -1e9, -1.0)  # (qwk, -int_mae, -cont_mae, alpha)
        best_dev_cont: List[float] = []
        for alpha in alpha_grid:
            blended = [alpha * a + (1.0 - alpha) * b for a, b in zip(pa_dev, pb_dev)]
            b_int = clip_round_predictions(blended, num_classes=NUM_CLASSES)
            m = compute_metrics(y_dev, b_int, num_classes=NUM_CLASSES)
            cont_mae = sum(abs(yt - yc) for yt, yc in zip(y_dev, blended)) / len(y_dev)
            key = (m["qwk"], -m["mae"], -cont_mae, alpha)
            if key > best_key:
                best_key = key
                best_alpha = alpha
                best_dev_cont = blended

        chosen_alphas[f"fold_{fold}"] = best_alpha
        fold_dev_summary[f"fold_{fold}"] = {
            "alpha": best_alpha,
            "inner_dev_qwk": round(best_key[0], 6),
            "inner_dev_mae": round(-best_key[1], 6),
        }

        for i, pc, pi in zip(dev_ids, best_dev_cont, clip_round_predictions(best_dev_cont)):
            ref = dev_a[fold][i]
            all_dev_rows.append({
                "essay_idx": i,
                "fold": fold,
                "Student_ID": ref["Student_ID"],
                "exam_id": ref["exam_id"],
                "y_true": int(ref["y_true"]),
                "y_pred_cont": round(pc, 6),
                "y_pred_int": int(pi),
            })

        # Apply chosen alpha_f* ONCE to untouched outer_test
        pa_te = [float(te_a[fold][i]["y_pred_cont"]) for i in te_ids]
        pb_te = [float(te_b[fold][i]["y_pred_cont"]) for i in te_ids]
        te_blended = [best_alpha * a + (1.0 - best_alpha) * b for a, b in zip(pa_te, pb_te)]
        te_int = clip_round_predictions(te_blended, num_classes=NUM_CLASSES)

        for i, pc, pi in zip(te_ids, te_blended, te_int):
            ref = te_a[fold][i]
            standalone_a_test_ints.append(int(ref["y_pred_int"]))
            standalone_b_test_ints.append(int(te_b[fold][i]["y_pred_int"]))
            all_test_rows.append({
                "essay_idx": i,
                "fold": fold,
                "Student_ID": ref["Student_ID"],
                "exam_id": ref["exam_id"],
                "y_true": int(ref["y_true"]),
                "y_pred_cont": round(pc, 6),
                "y_pred_int": int(pi),
            })

    y_true_all = [int(r["y_true"]) for r in all_test_rows]
    y_ens_all = [int(r["y_pred_int"]) for r in all_test_rows]
    student_ids_all = [str(r["Student_ID"]) for r in all_test_rows]

    alpha_vals = list(chosen_alphas.values())
    mean_alpha = sum(alpha_vals) / len(alpha_vals)
    std_alpha = math.sqrt(sum((a - mean_alpha) ** 2 for a in alpha_vals) / len(alpha_vals))

    metadata: Dict[str, Any] = {
        "family": "late_fusion",
        "model_a": model_a,
        "model_b": model_b,
        "alpha_grid_steps": alpha_steps,
        "chosen_alphas_per_fold": chosen_alphas,
        "alpha_mean_std": {"mean": round(mean_alpha, 4), "std": round(std_alpha, 4)},
        "inner_dev_selection": fold_dev_summary,
        "bootstrap_vs_model_a_qwk_essay": paired_bootstrap_test(
            y_true_all, y_ens_all, standalone_a_test_ints, metric="qwk", n_boot=n_boot, seed=seed
        ),
        "bootstrap_vs_model_a_qwk_student_cluster": paired_bootstrap_test(
            y_true_all, y_ens_all, standalone_a_test_ints, metric="qwk", n_boot=n_boot, seed=seed, cluster_ids=student_ids_all
        ),
        "bootstrap_vs_model_a_mae_student_cluster": paired_bootstrap_test(
            y_true_all, y_ens_all, standalone_a_test_ints, metric="mae", n_boot=n_boot, seed=seed, cluster_ids=student_ids_all
        ),
    }

    _save_dev_predictions(fusion_name, all_dev_rows, results_dir)
    return save_model_oof_and_metrics(fusion_name, all_test_rows, results_dir=results_dir, metadata=metadata)


def run_standard_late_fusion_suite(
    results_dir: Path = Path("results"),
    n_boot: int = 5000,
) -> Dict[str, Any]:
    """Run all available standard RQ3 Late Fusion pairs strictly from saved OOF/dev predictions."""
    pairs = [
        ("xlmr_coral", "feat24_corn_linear", "late_fusion_xlmr_coral__feat24_corn"),
        ("xlmr_coral", "lgbm_ordinal_feat24", "late_fusion_xlmr_coral__lgbm_ordinal"),
        ("rubert_coral", "feat24_corn_linear", "late_fusion_rubert_coral__feat24_corn"),
        ("rubert_coral", "lgbm_ordinal_feat24", "late_fusion_rubert_coral__lgbm_ordinal"),
        ("xlmr_coral", "rubert_coral", "late_fusion_xlmr_coral__rubert_coral"),
        ("xlmr_coral_cal", "feat24_corn_linear", "late_fusion_xlmr_coral_cal__feat24_corn"),
        ("xlmr_coral_cal", "lgbm_ordinal_feat24", "late_fusion_xlmr_coral_cal__lgbm_ordinal"),
        ("rubert_coral_cal", "feat24_corn_linear", "late_fusion_rubert_coral_cal__feat24_corn"),
        ("rubert_coral_cal", "lgbm_ordinal_feat24", "late_fusion_rubert_coral_cal__lgbm_ordinal"),
        ("xlmr_coral_cal", "rubert_coral_cal", "late_fusion_xlmr_coral_cal__rubert_coral_cal"),
    ]

    summaries: Dict[str, Any] = {}
    for ma, mb, fname in pairs:
        if is_model_complete(results_dir, ma) and is_model_complete(results_dir, mb):
            summaries[fname] = run_late_fusion_from_saved_oof(
                model_a=ma, model_b=mb, results_dir=results_dir, fusion_name=fname, n_boot=n_boot
            )
            cv = summaries[fname]["cv_fold_mean_std"]
            am = summaries[fname]["metadata"]["alpha_mean_std"]
            p_cl = summaries[fname]["metadata"]["bootstrap_vs_model_a_qwk_student_cluster"]["p_value_two_sided"]
            print(
                f"  {fname:<42} | alpha={am['mean']:.2f}±{am['std']:.2f} | "
                f"QWK={cv['qwk']['mean']:.4f}±{cv['qwk']['std']:.4f} | MAE={cv['mae']['mean']:.4f} | p_vs_A={p_cl:.4f}"
            )
        else:
            print(f"  [SKIP] {fname}: missing saved OOF/dev files for {ma} or {mb}")

    # Auto-select best deep & best tabular strictly on inner_dev QWK (zero test leakage)
    deep_cands = [
        "xlmr_mse", "xlmr_ce", "xlmr_coral", "xlmr_corn", "xlmr_coral_cal", "xlmr_corn_cal",
        "rubert_mse", "rubert_ce", "rubert_coral", "rubert_corn", "rubert_coral_cal", "rubert_corn_cal",
    ]
    feat_cands = [
        "feat24_ridge", "feat24_logreg_ce", "feat24_coral_linear", "feat24_coral_mlp",
        "feat24_corn_linear", "feat24_corn_mlp", "lgbm_reg_feat24", "lgbm_ordinal_feat24",
    ]
    avail_deep = [m for m in deep_cands if is_model_complete(results_dir, m)]
    avail_feat = [m for m in feat_cands if is_model_complete(results_dir, m)]
    if avail_deep and avail_feat:
        best_d, dq = select_best_model_by_dev_qwk(avail_deep, results_dir)
        best_f, fq = select_best_model_by_dev_qwk(avail_feat, results_dir)
        print(f"  Auto-selected on inner_dev: best_deep={best_d} (dev QWK={dq:.4f}) + best_feat={best_f} (dev QWK={fq:.4f})")
        summaries["late_fusion_best_deep__best_feat"] = run_late_fusion_from_saved_oof(
            model_a=best_d,
            model_b=best_f,
            results_dir=results_dir,
            fusion_name="late_fusion_best_deep__best_feat",
            n_boot=n_boot,
        )
    return summaries
