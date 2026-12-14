# -*- coding: utf-8 -*-
"""
Package the reproducible ARGF code into a lightweight zip.

Included: argf/, scripts/, tests/, figures/,
          all result JSON under outputs/ (real numbers), README and working md.
Excluded: cache/ (5 GB memmap, rebuildable), crossdomain_data/ (raw downloads),
          model weights (.pt) and prediction dumps (.npz).
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT.parent / "ARGF_code_package.zip"
PREFIX = "ARGF_code_package"

EXCLUDE_DIRS = {"cache", "crossdomain_data", "__pycache__", ".ipynb_checkpoints"}


def include_file(rel: Path) -> bool:
    parts = rel.parts
    if any(p in EXCLUDE_DIRS for p in parts):
        return False
    # inside outputs keep only JSON (real results), drop weights and dumps
    if parts and parts[0] == "outputs":
        return rel.suffix.lower() == ".json"
    # top-level deliverables: keep markdown but not the generated Word
    if len(parts) == 1:
        return rel.suffix.lower() in {".md", ".txt"}
    return True


def main():
    n_files = 0
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if not include_file(rel):
                continue
            arc = str(Path(PREFIX) / rel)
            zf.write(path, arc)
            n_files += 1
    size_mb = round(OUT_ZIP.stat().st_size / (1024 * 1024), 2)
    print("SAVED", OUT_ZIP)
    print("files:", n_files, "| size MB:", size_mb)


if __name__ == "__main__":
    main()
