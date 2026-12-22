"""Unified, leak-free deep Transformer fine-tuning engine for Russian L2 AES (Phase 3).

Supports any HuggingFace encoder backbone (default: `xlm-roberta-base` and
`DeepPavlov/rubert-base-cased`) across all four scoring objectives:
  - `mse`   : Linear scalar regression head + MSELoss
  - `ce`    : Nominal 8-class Softmax head + CrossEntropyLoss
  - `coral` : Shared-weight Consistent Rank Logits head + batch-mean CoralLoss
  - `corn`  : Independent conditional-subset heads + CornLoss (Shi, Cao & Raschka, 2023)

Key fixes over the original thesis notebooks (`05_deep_models/`):
1. Strict Nested Group CV: consumes canonical `data/processed/splits_5fold_group.csv`,
   trains strictly on `inner_train`, selects best epoch (and optional LR) strictly on
   `inner_dev` QWK, and evaluates ONCE on the untouched `outer_test` fold.
2. Zero Figure-7.7 risk: keeps best `state_dict` in memory with strict `coral_bias`
   roundtrip verification and asserts `assert_cm_matches_metrics()` on saved OOF results.
3. Explicit `nn.Dropout(0.1)` before every head, matching architectural documentation.
4. Transparent ordinal decoding: saves raw logits/probs and logs BOTH `expected_rank`
   (`round(sum(probs))`) and `threshold_0.5` (`sum(probs > 0.5)`) metrics for CORAL/CORN.
5. Saves BOTH `results/oof/<name>.csv` and `results/oof_dev/<name>_dev.csv` (for leak-free
   Phase 4 Late Fusion), plus per-fold epoch learning curves and Colab disconnect resume.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.eval_utils import (
    NUM_CLASSES,
    clip_round_predictions,
    compute_metrics,
    coral_logits_to_predictions,
    corn_logits_to_predictions,
    quadratic_weighted_kappa,
    save_model_oof_and_metrics,
)
from src.tabular_models import _make_oof_row, _save_dev_predictions, load_splits_and_table

BACKBONE_ALIASES: Dict[str, str] = {
    "xlm-roberta-base": "xlmr",
    "DeepPavlov/rubert-base-cased": "rubert",
    "ai-forever/ruRoberta-large": "ruroberta_large",
    "microsoft/mdeberta-v3-base": "mdeberta_v3",
}

VALID_HEADS: Tuple[str, ...] = ("mse", "ce", "coral", "corn")


@dataclasses.dataclass
class DeepTrainConfig:
    """Reproducible hyperparameter configuration for Transformer 5-fold nested CV."""

    backbone: str = "xlm-roberta-base"
    head: str = "coral"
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
    ordinal_decode_mode: Optional[str] = None
    seed: int = 42
    n_splits: int = 5
    use_amp: bool = True
    exclude_stubs: bool = False

    def __post_init__(self) -> None:
        if self.head not in VALID_HEADS:
            raise ValueError(f"Unsupported head '{self.head}'; expected one of {VALID_HEADS}")
        if self.lr_candidates is None:
            self.lr_candidates = default_lr_candidates(self.head, tune_lr=self.tune_lr)
        if self.calibrated:
            if self.head_weight_lr is None:
                self.head_weight_lr = 2e-4
            if self.head_bias_lr is None:
                self.head_bias_lr = 5e-3
            if self.init_prior_bias is None:
                self.init_prior_bias = self.head in ("coral", "corn")
            if self.ordinal_decode_mode is None:
                # Official Shi, Cao & Raschka (2023) CORN rule is threshold_0.5; CORAL uses expected_rank
                self.ordinal_decode_mode = "threshold_0.5" if self.head == "corn" else "expected_rank"
        else:
            if self.init_prior_bias is None:
                self.init_prior_bias = False
            if self.ordinal_decode_mode is None:
                self.ordinal_decode_mode = "expected_rank"

    @property
    def model_name(self) -> str:
        cal_suf = "_cal" if self.calibrated else ""
        stub_suf = "_no_stubs" if self.exclude_stubs else ""
        return make_deep_model_name(self.backbone, self.head, suffix=f"{cal_suf}{stub_suf}")

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["lr_candidates"] = list(self.lr_candidates) if self.lr_candidates else []
        d["model_name"] = self.model_name
        return d


def make_deep_model_name(backbone: str, head: str, suffix: str = "") -> str:
    """Canonical model identifier used for OOF CSVs, metrics JSONs, and leaderboards."""
    if head not in VALID_HEADS:
        raise ValueError(f"Unsupported head '{head}'; expected one of {VALID_HEADS}")
    alias = BACKBONE_ALIASES.get(backbone)
    if alias is None:
        alias = backbone.split("/")[-1].lower().replace("-", "_")
    return f"{alias}_{head}{suffix}"


def default_lr_candidates(head: str, tune_lr: bool = False) -> Tuple[float, ...]:
    """Return inner-dev LR grid (or fast thesis-aligned single LR when tune_lr=False)."""
    if tune_lr:
        return (1e-5, 2e-5)
    return (1e-5,) if head in ("coral", "corn") else (2e-5,)


def compute_coral_prior_biases(
    train_labels: Sequence[int],
    num_classes: int = NUM_CLASSES,
    eps: float = 0.5,
) -> List[float]:
    """Empirical cumulative log-odds logit(P_train(y > k)) for CORAL bias initialization.

    Computed strictly on `inner_train` labels (zero leakage). Laplace smoothing (`eps=0.5`)
    guarantees finite, strictly decreasing thresholds b_0 > b_1 > ... > b_{K-2}.
    """
    n = len(train_labels)
    if n == 0:
        raise ValueError("Empty train_labels for CORAL prior bias computation.")
    biases: List[float] = []
    for k in range(num_classes - 1):
        pos = sum(1 for y in train_labels if int(y) > k)
        p = (pos + eps) / (n + 2.0 * eps)
        biases.append(math.log(p / (1.0 - p)))
    return biases


def compute_corn_prior_biases(
    train_labels: Sequence[int],
    num_classes: int = NUM_CLASSES,
    eps: float = 0.5,
) -> List[float]:
    """Empirical conditional log-odds logit(P_train(y > k | y >= k)) for CORN bias init."""
    if not train_labels:
        raise ValueError("Empty train_labels for CORN prior bias computation.")
    biases: List[float] = []
    for k in range(num_classes - 1):
        elig = sum(1 for y in train_labels if int(y) >= k)
        pos = sum(1 for y in train_labels if int(y) > k)
        p = (pos + eps) / (elig + 2.0 * eps)
        biases.append(math.log(p / (1.0 - p)))
    return biases


def _softmax(row: Sequence[float]) -> List[float]:
    m = max(float(v) for v in row)
    exps = [math.exp(float(v) - m) for v in row]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def decode_head_outputs(
    head: str,
    raw_outputs: Sequence[Sequence[float]],
    num_classes: int = NUM_CLASSES,
    ordinal_mode: str = "expected_rank",
) -> Tuple[List[float], List[int], List[Dict[str, Any]]]:
    """Pure-Python canonical decoder for all 4 Transformer heads.

    Returns (y_pred_cont, y_pred_int, extra_cols_per_row):
    - `mse`  : scalar -> clipped & rounded int
    - `ce`   : softmax expected score sum_k k*p_k (continuous), argmax (int), plus prob_0..prob_7
    - `coral`: cumulative sigmoid probs; `ordinal_mode` selects primary int ('expected_rank' or 'threshold_0.5')
               and stores both `y_pred_int_exp` and `y_pred_int_thr05` plus `logit_0..logit_6`
    - `corn` : chain-rule cumulative probs; `ordinal_mode` selects primary int and stores both + logits
    """
    if head == "mse":
        cont = [float(r[0]) if isinstance(r, (list, tuple)) else float(r) for r in raw_outputs]
        ints = clip_round_predictions(cont, num_classes=num_classes)
        extras = [{} for _ in cont]
        return cont, ints, extras

    if head == "ce":
        cont, ints, extras = [], [], []
        for row in raw_outputs:
            probs = _softmax(row)
            exp_val = sum(k * p for k, p in enumerate(probs))
            pred_cls = max(range(len(probs)), key=lambda k: probs[k])
            cont.append(exp_val)
            ints.append(pred_cls)
            extras.append({f"prob_{k}": round(probs[k], 6) for k in range(len(probs))})
        return cont, ints, extras

    if head in ("coral", "corn"):
        fn = coral_logits_to_predictions if head == "coral" else corn_logits_to_predictions
        cont, exp_ints = fn(raw_outputs, mode="expected_rank")
        _, thr_ints = fn(raw_outputs, mode="threshold_0.5")
        if ordinal_mode == "expected_rank":
            primary_ints = exp_ints
        elif ordinal_mode == "threshold_0.5":
            primary_ints = thr_ints
        else:
            raise ValueError(f"Unsupported ordinal_mode '{ordinal_mode}'")
        extras = []
        for row, ei, ti in zip(raw_outputs, exp_ints, thr_ints):
            ex: Dict[str, Any] = {"y_pred_int_exp": int(ei), "y_pred_int_thr05": int(ti)}
            for k, val in enumerate(row):
                ex[f"logit_{k}"] = round(float(val), 6)
            extras.append(ex)
        return cont, primary_ints, extras

    raise ValueError(f"Unsupported head '{head}'")


def summarize_token_lengths(
    lengths: Sequence[int],
    labels: Sequence[int],
    max_len: int = 512,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """Aggregate PII-free subword token-length and truncation statistics."""
    n = len(lengths)
    if n == 0:
        raise ValueError("Empty token length sequence.")
    assert len(labels) == n

    def _pct(sorted_vals: List[int], p: float) -> float:
        idx = min(len(sorted_vals) - 1, max(0, int(round(p * (len(sorted_vals) - 1)))))
        return float(sorted_vals[idx])

    arr = sorted(int(x) for x in lengths)
    n_over = sum(1 for x in arr if x > max_len)

    per_class: Dict[str, Any] = {}
    for c in range(num_classes):
        c_vals = sorted(int(l) for l, y in zip(lengths, labels) if int(y) == c)
        if not c_vals:
            per_class[str(c)] = {"n": 0, "median": 0.0, "p95": 0.0, "n_over_max_len": 0, "pct_over_max_len": 0.0}
            continue
        c_over = sum(1 for x in c_vals if x > max_len)
        per_class[str(c)] = {
            "n": len(c_vals),
            "median": _pct(c_vals, 0.50),
            "p95": _pct(c_vals, 0.95),
            "max": c_vals[-1],
            "n_over_max_len": c_over,
            "pct_over_max_len": round(100.0 * c_over / len(c_vals), 2),
        }

    return {
        "n": n,
        "max_len": max_len,
        "min": arr[0],
        "median": _pct(arr, 0.50),
        "mean": round(sum(arr) / n, 2),
        "p90": _pct(arr, 0.90),
        "p95": _pct(arr, 0.95),
        "max": arr[-1],
        "n_over_max_len": n_over,
        "pct_over_max_len": round(100.0 * n_over / n, 2),
        "per_class": per_class,
    }


def is_model_complete(results_dir: Path, model_name: str) -> bool:
    """Check whether all 3 verified outputs exist for Colab resume skipping."""
    return (
        (results_dir / "metrics" / f"{model_name}.json").exists()
        and (results_dir / "oof" / f"{model_name}.csv").exists()
        and (results_dir / "oof_dev" / f"{model_name}_dev.csv").exists()
    )


def fold_cache_path(results_dir: Path, model_name: str, fold: int) -> Path:
    return results_dir / "tmp_folds" / f"{model_name}_fold_{fold}.json"


def run_token_length_audit(
    data_path: Path = Path("data/processed/training_data_clean.csv"),
    backbones: Sequence[str] = ("xlm-roberta-base", "DeepPavlov/rubert-base-cased"),
    max_len: int = 512,
    out_path: Path = Path("results/token_length_audit.json"),
) -> Dict[str, Any]:
    """Compute exact subword token lengths & 512-truncation stats using HF tokenizers."""
    from transformers import AutoTokenizer

    with data_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]

    audit: Dict[str, Any] = {}
    for backbone in backbones:
        tok = AutoTokenizer.from_pretrained(backbone)
        enc = tok(texts, truncation=False, add_special_tokens=True)
        lengths = [len(ids) for ids in enc["input_ids"]]
        audit[backbone] = summarize_token_lengths(lengths, labels, max_len=max_len)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


# ---------------------------------------------------------------------------
# PyTorch Model Definitions & Losses (lazy torch import for pure-Python local tests)
# ---------------------------------------------------------------------------
def build_ordinal_transformer(
    backbone: str,
    head: str,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.1,
    encoder_override: Any = None,
):
    """Instantiate a Transformer encoder with Dropout(dropout) and the requested head.

    `encoder_override` allows fast offline unit testing with a tiny mock nn.Module.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CoralHead(nn.Module):
        """Consistent Rank Logits layer (Cao, Mirjalili & Raschka, 2020).

        Projects hidden representation via ONE shared weight vector w -> scalar score,
        then adds K-1 learnable rank biases (`coral_bias`).
        """

        def __init__(self, in_features: int, n_classes: int) -> None:
            super().__init__()
            self.fc = nn.Linear(in_features, 1, bias=False)
            self.coral_bias = nn.Parameter(torch.zeros(n_classes - 1, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x) + self.coral_bias

    class TransformerAESModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if encoder_override is not None:
                self.encoder = encoder_override
                hidden_size = int(encoder_override.config.hidden_size)
            else:
                from transformers import AutoModel

                self.encoder = AutoModel.from_pretrained(backbone)
                hidden_size = int(self.encoder.config.hidden_size)

            self.head_type = head
            self.num_classes = num_classes
            self.dropout = nn.Dropout(dropout)

            if head == "mse":
                self.head = nn.Linear(hidden_size, 1)
            elif head == "ce":
                self.head = nn.Linear(hidden_size, num_classes)
            elif head == "coral":
                self.head = CoralHead(hidden_size, num_classes)
            elif head == "corn":
                self.head = nn.Linear(hidden_size, num_classes - 1)
            else:
                raise ValueError(f"Unsupported head '{head}'")

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
        ) -> Dict[str, Any]:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self.dropout(outputs.last_hidden_state[:, 0, :])
            logits = self.head(pooled)

            loss = None
            if labels is not None:
                loss = compute_head_loss(self.head_type, logits, labels, num_classes=self.num_classes)
            return {"loss": loss, "logits": logits}

    def compute_head_loss(
        head_type: str,
        logits: torch.Tensor,
        labels: torch.Tensor,
        num_classes: int = NUM_CLASSES,
    ) -> torch.Tensor:
        logits_f = logits.float()
        if head_type == "mse":
            return F.mse_loss(logits_f.squeeze(-1), labels.float())
        if head_type == "ce":
            return F.cross_entropy(logits_f, labels.long())
        if head_type == "coral":
            # Batch-mean sum of K-1 binary cross-entropies (exact CoralLoss)
            levels = torch.arange(num_classes - 1, device=logits.device).unsqueeze(0)
            targets = (labels.long().unsqueeze(1) > levels).float()
            return F.binary_cross_entropy_with_logits(logits_f, targets, reduction="none").sum(dim=1).mean()
        if head_type == "corn":
            # Conditional subset BCE over S_k = {i : y_i >= k} (exact CornLoss)
            y = labels.long()
            total = logits_f.new_tensor(0.0)
            active = 0
            for k in range(num_classes - 1):
                mask = y >= k
                if mask.any():
                    target_k = (y[mask] > k).float()
                    total = total + F.binary_cross_entropy_with_logits(logits_f[mask, k], target_k, reduction="mean")
                    active += 1
            return total / max(active, 1)
        raise ValueError(f"Unsupported head_type '{head_type}'")

    model = TransformerAESModel()
    model.compute_head_loss = compute_head_loss  # expose for tests
    return model


def verify_state_dict_roundtrip(model: Any, saved_state: Dict[str, Any], tol: float = 1e-6) -> None:
    """Verify every parameter (especially `head.coral_bias`) matches bit-for-bit after reload."""
    import torch

    current = model.state_dict()
    assert set(current.keys()) == set(saved_state.keys()), "State dict key mismatch after reload!"
    for k, ref_tensor in saved_state.items():
        cur_tensor = current[k].detach().cpu()
        if not torch.allclose(cur_tensor, ref_tensor.detach().cpu(), atol=tol, rtol=0.0):
            raise AssertionError(f"Parameter '{k}' diverged after state_dict reload!")


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_dataloader(
    records: Sequence[Dict[str, Any]],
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

    class EssayDataset(Dataset):
        def __len__(self) -> int:
            return len(labels)

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            return {
                "input_ids": enc["input_ids"][idx],
                "attention_mask": enc["attention_mask"][idx],
                "labels": torch.tensor(labels[idx], dtype=torch.long),
            }

    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        EssayDataset(),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def _predict_loader(model: Any, loader: Any, device: Any) -> List[List[float]]:
    import torch

    model.eval()
    all_logits: List[List[float]] = []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            logits = out["logits"].detach().float().cpu()
            if logits.ndim == 1:
                logits = logits.unsqueeze(-1)
            all_logits.extend(logits.tolist())
    return all_logits


def build_differential_optimizer(
    model: Any,
    backbone_lr: float,
    weight_decay: float,
    head_weight_lr: Optional[float] = None,
    head_bias_lr: Optional[float] = None,
):
    """Build AdamW with separate parameter groups so ordinal head biases don't freeze at 1e-5."""
    import torch

    if head_weight_lr is None and head_bias_lr is None:
        return torch.optim.AdamW(model.parameters(), lr=backbone_lr, weight_decay=weight_decay)

    hw_lr = head_weight_lr if head_weight_lr is not None else backbone_lr
    hb_lr = head_bias_lr if head_bias_lr is not None else backbone_lr
    no_decay_terms = ("bias", "LayerNorm.weight", "layer_norm.weight")

    bb_decay, bb_nodecay, hd_weight, hd_bias = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("head."):
            if "bias" in name:
                hd_bias.append(param)
            else:
                hd_weight.append(param)
        elif any(nd in name for nd in no_decay_terms):
            bb_nodecay.append(param)
        else:
            bb_decay.append(param)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": backbone_lr, "weight_decay": 0.0})
    if hd_weight:
        groups.append({"params": hd_weight, "lr": hw_lr, "weight_decay": weight_decay})
    if hd_bias:
        groups.append({"params": hd_bias, "lr": hb_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def apply_prior_bias_init(
    model: Any,
    head_type: str,
    train_labels: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> Optional[List[float]]:
    """Initialize CORAL or CORN head biases to empirical inner_train log-odds."""
    import torch

    if head_type == "coral":
        priors = compute_coral_prior_biases(train_labels, num_classes=num_classes)
        with torch.no_grad():
            model.head.coral_bias.copy_(torch.tensor(priors, dtype=model.head.coral_bias.dtype, device=model.head.coral_bias.device))
        return priors
    if head_type == "corn":
        priors = compute_corn_prior_biases(train_labels, num_classes=num_classes)
        with torch.no_grad():
            model.head.bias.copy_(torch.tensor(priors, dtype=model.head.bias.dtype, device=model.head.bias.device))
        return priors
    return None


def _train_single_lr_run(
    cfg: DeepTrainConfig,
    train_loader: Any,
    train_labels: Sequence[int],
    dev_loader: Any,
    dev_labels: Sequence[int],
    lr: float,
    device: Any,
    run_seed: int,
) -> Tuple[float, int, Dict[str, Any], List[Dict[str, float]], Optional[List[float]]]:
    """Train one Transformer run on inner_train, early-stopping strictly on inner_dev QWK."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    _seed_everything(run_seed)
    model = build_ordinal_transformer(
        backbone=cfg.backbone,
        head=cfg.head,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
    ).to(device)

    init_priors: Optional[List[float]] = None
    if cfg.init_prior_bias and cfg.head in ("coral", "corn"):
        init_priors = apply_prior_bias_init(model, cfg.head, train_labels, num_classes=cfg.num_classes)

    optimizer = build_differential_optimizer(
        model,
        backbone_lr=lr,
        weight_decay=cfg.weight_decay,
        head_weight_lr=cfg.head_weight_lr,
        head_bias_lr=cfg.head_bias_lr,
    )
    total_steps = max(len(train_loader) * cfg.epochs, 1)
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    best_qwk = -1e9
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    stale_epochs = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            scheduler.step()
            total_loss += float(loss.detach().cpu().item())

        avg_train_loss = total_loss / max(len(train_loader), 1)
        dev_raw = _predict_loader(model, dev_loader, device)
        _, dev_int, _ = decode_head_outputs(
            cfg.head, dev_raw, num_classes=cfg.num_classes, ordinal_mode=cfg.ordinal_decode_mode or "expected_rank"
        )
        dev_m = compute_metrics(dev_labels, dev_int, num_classes=cfg.num_classes)

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "dev_qwk": dev_m["qwk"],
            "dev_mae": dev_m["mae"],
            "dev_acc": dev_m["accuracy"],
        })

        if dev_m["qwk"] > best_qwk + 1e-5:
            best_qwk = dev_m["qwk"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break

    assert best_state is not None, "Training produced no valid checkpoint."
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_qwk, best_epoch, best_state, history, init_priors


def run_transformer_cv(
    cfg: DeepTrainConfig,
    splits_path: Path = Path("data/processed/splits_5fold_group.csv"),
    data_path: Path = Path("data/processed/training_data_clean.csv"),
    results_dir: Path = Path("results"),
    skip_if_exists: bool = True,
) -> Dict[str, Any]:
    """Run strict nested 5-fold group CV for one (backbone, head) configuration.

    Supports fold-level resume caching in `results/tmp_folds/` so a Google Colab
    disconnect never loses completed folds.
    """
    import torch
    from transformers import AutoTokenizer

    model_name = cfg.model_name
    if skip_if_exists and is_model_complete(results_dir, model_name):
        print(f"[SKIP] {model_name} already completed -> loading {results_dir / 'metrics' / f'{model_name}.json'}")
        return json.loads((results_dir / "metrics" / f"{model_name}.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running {model_name} ({cfg.backbone} + {cfg.head}) on {device} ===")

    rows = load_splits_and_table(splits_path, data_path, exclude_stubs=cfg.exclude_stubs)
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)

    all_test_rows: List[Dict[str, Any]] = []
    all_dev_rows: List[Dict[str, Any]] = []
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

        train_loader = _make_dataloader(tr_rows, tokenizer, cfg.max_len, cfg.batch_size, shuffle=True, seed=cfg.seed + fold)
        dev_loader = _make_dataloader(dev_rows, tokenizer, cfg.max_len, cfg.eval_batch_size, shuffle=False, seed=cfg.seed)
        te_loader = _make_dataloader(te_rows, tokenizer, cfg.max_len, cfg.eval_batch_size, shuffle=False, seed=cfg.seed)

        best_lr = cfg.lr_candidates[0]
        best_dev_qwk = -1e9
        best_epoch = 0
        best_state: Optional[Dict[str, Any]] = None
        best_history: List[Dict[str, float]] = []
        best_init_priors: Optional[List[float]] = None

        for lr_idx, lr in enumerate(cfg.lr_candidates or (1e-5,)):
            dq, ep, state, hist, priors = _train_single_lr_run(
                cfg=cfg,
                train_loader=train_loader,
                train_labels=tr_labels,
                dev_loader=dev_loader,
                dev_labels=dev_labels,
                lr=lr,
                device=device,
                run_seed=cfg.seed + fold * 10 + lr_idx,
            )
            if dq > best_dev_qwk:
                best_dev_qwk = dq
                best_lr = lr
                best_epoch = ep
                best_state = state
                best_history = hist
                best_init_priors = priors

        # Reload best checkpoint cleanly and verify bit-for-bit parameter & coral_bias fidelity
        eval_model = build_ordinal_transformer(
            backbone=cfg.backbone,
            head=cfg.head,
            num_classes=cfg.num_classes,
            dropout=cfg.dropout,
        ).to(device)
        assert best_state is not None
        eval_model.load_state_dict(best_state, strict=True)
        verify_state_dict_roundtrip(eval_model, best_state)

        dev_raw = _predict_loader(eval_model, dev_loader, device)
        te_raw = _predict_loader(eval_model, te_loader, device)

        coral_biases = (
            eval_model.head.coral_bias.detach().cpu().tolist()
            if cfg.head == "coral"
            else None
        )
        corn_biases = (
            eval_model.head.bias.detach().cpu().tolist()
            if cfg.head == "corn"
            else None
        )

        del eval_model, best_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dec_mode = cfg.ordinal_decode_mode or "expected_rank"
        dev_cont, dev_int, dev_extra = decode_head_outputs(cfg.head, dev_raw, num_classes=cfg.num_classes, ordinal_mode=dec_mode)
        te_cont, te_int, te_extra = decode_head_outputs(cfg.head, te_raw, num_classes=cfg.num_classes, ordinal_mode=dec_mode)

        fold_dev_records = [
            {**_make_oof_row(r, fold, pc, pi), **ex}
            for r, pc, pi, ex in zip(dev_rows, dev_cont, dev_int, dev_extra)
        ]
        fold_test_records = [
            {**_make_oof_row(r, fold, pc, pi), **ex}
            for r, pc, pi, ex in zip(te_rows, te_cont, te_int, te_extra)
        ]

        te_m = compute_metrics(te_labels, te_int, num_classes=cfg.num_classes)
        fold_meta: Dict[str, Any] = {
            "chosen_lr": best_lr,
            "best_epoch": best_epoch,
            "inner_dev_qwk": round(best_dev_qwk, 6),
            "test_qwk": te_m["qwk"],
            "test_mae": te_m["mae"],
            "test_rmse": te_m["rmse"],
            "test_acc": te_m["accuracy"],
            "history": best_history,
        }
        if best_init_priors is not None:
            fold_meta["initial_prior_biases"] = [round(b, 6) for b in best_init_priors]
        if coral_biases is not None:
            fold_meta["learned_coral_biases"] = [round(b, 6) for b in coral_biases]
        if corn_biases is not None:
            fold_meta["learned_corn_biases"] = [round(b, 6) for b in corn_biases]

        print(
            f"  Fold {fold} (lr={best_lr:.0e}, ep={best_epoch}) | "
            f"DevQWK={best_dev_qwk:.4f} | TestQWK={te_m['qwk']:.4f} | "
            f"TestMAE={te_m['mae']:.4f} | TestAcc={te_m['accuracy']:.4f}"
        )

        # Persist per-fold cache for Colab disconnect resilience
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"dev_rows": fold_dev_records, "test_rows": fold_test_records, "fold_meta": fold_meta}, indent=2),
            encoding="utf-8",
        )
        all_dev_rows.extend(fold_dev_records)
        all_test_rows.extend(fold_test_records)
        fold_diagnostics[f"fold_{fold}"] = fold_meta

    metadata: Dict[str, Any] = {
        "family": "transformer",
        "config": cfg.to_dict(),
        "fold_diagnostics": fold_diagnostics,
    }
    # Log BOTH expected-rank and threshold-0.5 pooled OOF decodings transparently
    if cfg.head in ("coral", "corn"):
        y_all = [int(r["y_true"]) for r in all_test_rows]
        p_thr05 = [int(r["y_pred_int_thr05"]) for r in all_test_rows]
        metadata["threshold_0_5_ablation_pooled_oof"] = compute_metrics(
            y_all, p_thr05, num_classes=cfg.num_classes
        )
        if "y_pred_int_exp" in all_test_rows[0]:
            p_exp = [int(r["y_pred_int_exp"]) for r in all_test_rows]
            metadata["expected_rank_ablation_pooled_oof"] = compute_metrics(
                y_all, p_exp, num_classes=cfg.num_classes
            )

    _save_dev_predictions(model_name, all_dev_rows, results_dir)
    summary = save_model_oof_and_metrics(
        model_name=model_name,
        oof_rows=all_test_rows,
        results_dir=results_dir,
        metadata=metadata,
    )

    cv = summary["cv_fold_mean_std"]
    coarse = summary["pooled_oof_coarse_3band"]
    exam = summary["exam_level_oof"]["fine_8class"]
    print(
        f"==> FINAL {model_name}: QWK={cv['qwk']['mean']:.4f}±{cv['qwk']['std']:.4f} | "
        f"MAE={cv['mae']['mean']:.4f}±{cv['mae']['std']:.4f} | RMSE={cv['rmse']['mean']:.4f} | "
        f"Acc={cv['accuracy']['mean']:.4f} | CoarseAcc={coarse['accuracy']:.4f} | ExamQWK={exam['qwk']:.4f}"
    )
    return summary


def run_all_phase3_models(
    backbones: Sequence[str] = ("xlm-roberta-base", "DeepPavlov/rubert-base-cased"),
    heads: Sequence[str] = ("mse", "ce", "coral", "corn"),
    tune_lr: bool = False,
    splits_path: Path = Path("data/processed/splits_5fold_group.csv"),
    data_path: Path = Path("data/processed/training_data_clean.csv"),
    results_dir: Path = Path("results"),
    skip_if_exists: bool = True,
    exclude_stubs: bool = False,
) -> Dict[str, Any]:
    """Run token-length 512-truncation audit + all (backbone x head) Transformer models."""
    print("Step 1/2: Running 512-token truncation audit...")
    run_token_length_audit(
        data_path=data_path,
        backbones=backbones,
        max_len=512,
        out_path=results_dir / "token_length_audit.json",
    )

    print("Step 2/2: Running nested 5-fold group CV for all Transformer models...")
    all_summaries: Dict[str, Any] = {}
    for backbone in backbones:
        for head in heads:
            cfg = DeepTrainConfig(
                backbone=backbone,
                head=head,
                tune_lr=tune_lr,
                exclude_stubs=exclude_stubs,
            )
            all_summaries[cfg.model_name] = run_transformer_cv(
                cfg=cfg,
                splits_path=splits_path,
                data_path=data_path,
                results_dir=results_dir,
                skip_if_exists=skip_if_exists,
            )
    return all_summaries
