# -*- coding: utf-8 -*-
"""Train one fusion configuration and evaluate it on the held-out test set."""
import json
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .baselines import ARGFFusionModel, build_config
from .paths import PATHS


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_deterministic_seed(seed: int) -> None:
    """Seed all RNGs and enable deterministic CUDA execution.

    The legacy helper only seeded Python/NumPy/torch. Deterministic cuDNN and
    deterministic algorithms are required for a run to be reproducible across
    separate processes. ``warn_only`` keeps training alive if an operator lacks a
    deterministic kernel, while still making the execution deterministic for
    the common layers used here.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _class_weights(dataset, device, power: float = 0.5):
    labels = np.asarray(dataset.labels)
    counts = np.bincount(labels, minlength=labels.max() + 1).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = (len(labels) / (len(counts) * counts)) ** power
    return torch.tensor(w, dtype=torch.float32, device=device)


def _run_batches(model, loader, device):
    model.eval()
    probs, labels, sids, mod = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            logits = model(b)["logits"]
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            labels.append(b["label"].cpu().numpy())
            sids.extend(b["site_id"])
            mod.extend(b["mod_type"])
    return (
        np.concatenate(probs),
        np.concatenate(labels),
        sids,
        mod,
    )


def train_and_evaluate(
    bundle,
    strategy: str,
    epochs: int = 50,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_accum: int = 4,
    patience: int = 8,
    seed: int = 42,
    class_weight_power: float = 0.5,
    config_overrides: Optional[Dict[str, object]] = None,
    tag: Optional[str] = None,
    reuse_cached: bool = True,
) -> Dict[str, object]:
    v4, base = bundle.original_modules
    device = _device()
    set_deterministic_seed(seed)

    # an independent label space (e.g. mouse) supplies its own evaluator
    eval_fn = getattr(bundle, "evaluate_fn", None) or base.evaluate

    cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
    if config_overrides:
        for k, v in config_overrides.items():
            setattr(cfg, k, v)

    # resume: if a model was already saved for this tag, load it and skip training
    cached_model = PATHS.outputs / tag / "model.pt" if tag else None
    if reuse_cached and cached_model is not None and cached_model.exists():
        model = ARGFFusionModel(cfg, strategy=strategy).to(device)
        model.load_state_dict(torch.load(cached_model, map_location=device))
        model.eval()
        t_probs, t_labels, t_sids, t_mod = _run_batches(model, bundle.test_loader, device)
        print(f"[{strategy}] reusing cached model {cached_model}", flush=True)
        return {
            "strategy": strategy, "seed": seed, "test_metrics": eval_fn(t_probs, t_labels),
            "history": [], "test_site_ids": t_sids, "test_probs": t_probs,
            "test_labels": t_labels, "test_cluster_ids": bundle.test_cluster_ids,
            "class_names": bundle.class_names,
        }

    model = ARGFFusionModel(cfg, strategy=strategy).to(device)

    weights = _class_weights(bundle.train_loader.dataset, device, power=class_weight_power)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score, best_state, no_improve = -1.0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running, n = 0.0, 0
        for step, batch in enumerate(bundle.train_loader):
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            logits = model(b)["logits"]
            loss = criterion(logits, b["label"]) / grad_accum
            loss.backward()
            running += float(loss.detach()) * grad_accum * b["label"].shape[0]
            n += b["label"].shape[0]
            if (step + 1) % grad_accum == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
        scheduler.step()

        v_probs, v_labels, _, _ = _run_batches(model, bundle.valid_loader, device)
        v_metrics = eval_fn(v_probs, v_labels)
        score = float(v_metrics["macro_AUPR_ovr"])
        history.append({"epoch": epoch, "train_loss": running / max(n, 1), "valid_macro_AUPR": score})
        if score > best_score + 1e-4:
            best_score, no_improve = score, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            no_improve += 1
        print(f"[{strategy}] epoch {epoch} loss {running/max(n,1):.4f} valid macroAUPR {score:.4f} best {best_score:.4f}", flush=True)
        if no_improve >= patience:
            print(f"[{strategy}] early stop at epoch {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    t_probs, t_labels, t_sids, t_mod = _run_batches(model, bundle.test_loader, device)
    test_metrics = eval_fn(t_probs, t_labels)

    result = {
        "strategy": strategy,
        "seed": seed,
        "best_valid_macro_AUPR": best_score,
        "test_metrics": test_metrics,
        "history": history,
        "test_site_ids": t_sids,
        "test_probs": t_probs,
        "test_labels": t_labels,
        "test_cluster_ids": bundle.test_cluster_ids,
        "class_names": bundle.class_names,
    }
    if tag:
        out = PATHS.outputs / tag
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        (out / "metrics.json").write_text(
            json.dumps({k: v for k, v in result.items() if k not in
                        ("test_probs", "test_labels", "test_cluster_ids", "test_site_ids")},
                       default=str, indent=2),
            encoding="utf-8",
        )
    return result
