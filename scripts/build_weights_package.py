# -*- coding: utf-8 -*-
"""Build the released trained-weights package with SHA-256 checksums.

Bundles every checkpoint referenced by the manuscript (main seven strategies,
multi-seed and sensitivity runs, cross-species and held-out-region models) but
excludes development/diagnostic checkpoints. The same script writes a manifest
of relative paths and SHA-256 hashes so a downloader can verify integrity.
"""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# Single source of truth for the package README, so the standalone text and
# the bundled copy never drift apart.
README_TEXT = (
    "ARGF trained checkpoints. Each entry maps a relative model.pt path "
    "to its SHA-256 and byte size. This package contains weights and "
    "checksums only and does not include the datasets, source code or "
    "runtime. Load with "
    "ARGFFusionModel.load_state_dict(torch.load(path)) using the code "
    "package and a compatible environment after obtaining the external "
    "data.\n")

# checkpoints referenced by the manuscript (relative to outputs/).
WEIGHT_TAGS = [
    "e1/B0_sequence", "e1/B1_early", "e1/B2_late", "e1/B3_static_residual",
    "e1/B4_cross_attention", "e1/B5_highway", "e1/B6_argf",
    "e5/seed_42", "e5/seed_17", "e5/seed_73",
    "e5/weight_0.0", "e5/weight_0.5", "e5/weight_1.0",
    "e5/gateinit_-3.0", "e5/gateinit_-2.0", "e5/gateinit_-1.0",
    "e4_mouse/argf", "e4_mouse/sequence", "e4_region/CDS",
    "e2c/prior_-4.0", "e2c/prior_0.0",
]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {}
    total = 0
    for tag in WEIGHT_TAGS:
        model = OUT / tag / "model.pt"
        if not model.exists():
            raise FileNotFoundError(model)
        rel = model.relative_to(OUT).as_posix()
        manifest[rel] = {"sha256": sha256_of(model), "bytes": model.stat().st_size}
        total += model.stat().st_size

    package_path = ROOT.parent / "ARGF_trained_weights.zip"
    with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in manifest:
            zf.write(OUT / rel, arcname=rel)
        zf.writestr(
            "checksums.json",
            json.dumps(manifest, indent=2))
        zf.writestr(
            "WEIGHTS_README.txt",
            README_TEXT)
    print(f"weights package: {package_path}")
    print(f"checkpoints: {len(manifest)}, uncompressed total: {total/1e6:.1f} MB")


def write_readme_only():
    out_path = ROOT.parent / "WEIGHTS_README.txt"
    out_path.write_text(README_TEXT, encoding="utf-8")
    print(f"standalone README: {out_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme-only", action="store_true",
                    help="write only the latest WEIGHTS_README.txt, skip the zip")
    args = ap.parse_args()
    if args.readme_only:
        write_readme_only()
    else:
        main()
