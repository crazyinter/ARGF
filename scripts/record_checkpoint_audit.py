# -*- coding: utf-8 -*-
"""Record checkpoint provenance for the two seed-42 ARGF runs.

Captures the SHA-256 hash, best epoch, best validation score and test score of
the E1 and E5 seed-42 checkpoints, together with the determinism settings now
applied by the runner. This documents the run-to-run discrepancy rather than
hiding it, and gives the exact evidence used in the manuscript.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def best_epoch_from(metrics):
    history = metrics.get("history", [])
    if not history:
        return None
    best = max(history, key=lambda r: r["valid_macro_AUPR"])
    return best["epoch"]


def describe(tag, model_rel):
    metrics = json.loads((OUT / tag / "metrics.json").read_text(encoding="utf-8"))
    model_path = OUT / model_rel
    return {
        "tag": tag,
        "model_file": str(model_rel),
        "sha256": sha256_of(model_path),
        "epochs_run": len(metrics.get("history", [])),
        "best_epoch": best_epoch_from(metrics),
        "best_valid_macro_AUPR": metrics.get("best_valid_macro_AUPR"),
        "test_macro_AUPR": metrics["test_metrics"]["macro_AUPR_ovr"],
    }


def main():
    e1 = describe("e1/B6_argf", Path("e1/B6_argf/model.pt"))
    e5 = describe("e5/seed_42", Path("e5/seed_42/model.pt"))
    payload = {
        "checkpoints": {"E1_main": e1, "E5_seed42": e5},
        "test_score_gap": abs(e1["test_macro_AUPR"] - e5["test_macro_AUPR"]),
        "root_cause": (
            "The legacy seeding did not enable deterministic CUDA algorithms; "
            "the two independent processes stopped at different epochs and "
            "selected different checkpoints, giving different test scores."
        ),
        "determinism_now_applied": {
            "cudnn.deterministic": True,
            "cudnn.benchmark": False,
            "torch.use_deterministic_algorithms": True,
            "note": "warn_only=True for operators without a deterministic kernel",
        },
    }
    target = OUT / "checkpoint_audit"
    target.mkdir(parents=True, exist_ok=True)
    (target / "checkpoint_audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
