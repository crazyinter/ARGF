# -*- coding: utf-8 -*-
"""Smoke test: build a small bundle and run forward/backward for every strategy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn

from argf.data_builder import build_dataloaders
from argf.baselines import ARGFFusionModel, build_config, STRATEGIES

bundle = build_dataloaders(batch_size=32, max_rows=4000, seed=42)
print("classes:", bundle.class_names)
print("rbp_pos_shape:", bundle.rbp_pos_shape)
batch = next(iter(bundle.train_loader))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg = build_config(num_classes=len(bundle.class_names), rbp_pos_shape=bundle.rbp_pos_shape)
for strategy in STRATEGIES:
    model = ARGFFusionModel(cfg, strategy=strategy).to(device)
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    out = model(b)
    logits = out["logits"]
    loss = nn.CrossEntropyLoss()(logits, b["label"])
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    assert logits.shape == (b["label"].shape[0], len(bundle.class_names))
    print(f"{strategy:16s} logits {tuple(logits.shape)} loss {float(loss.detach()):.4f} params {n_params}")
print("SMOKE FORWARD PASSED")
