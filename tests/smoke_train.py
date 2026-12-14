# -*- coding: utf-8 -*-
"""End-to-end smoke test: train each strategy for 2 epochs on a small subset."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from argf.data_builder import build_dataloaders
from argf.runner import train_and_evaluate

bundle = build_dataloaders(batch_size=64, max_rows=6000, seed=42)
print("train/valid/test sizes:",
      len(bundle.train_loader.dataset), len(bundle.valid_loader.dataset), len(bundle.test_loader.dataset))

result = train_and_evaluate(bundle, strategy="argf", epochs=2, patience=99, seed=42)
print("test macro AUPR:", result["test_metrics"]["macro_AUPR_ovr"])
print("test metric keys:", list(result["test_metrics"].keys()))
print("SMOKE TRAIN PASSED")
