# -*- coding: utf-8 -*-
"""Centralised local paths so experiments do not hard-code server locations."""
from dataclasses import dataclass
from pathlib import Path

# Project root = parent of the argf package directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS = PROJECT_ROOT.parent / "assets"

FROZEN = ASSETS / "StructDualRM" / "BIB_strengthening_20261028" / "data" / "frozen_v1"
ORIGINAL_SRC = ASSETS / "StructDualRM_final_no_pair_20261106" / "src"

# External NaRMBench inputs
NARM = ASSETS / "StructDualRM" / "BIB_strengthening_20261028" / "data" / "external" / "narmbench" / "input_data"
NARM_RBP_MEMMAP = ASSETS / "external_stage3_narmbench_20261017" / "input" / "features" / "rbp_memmap"


@dataclass(frozen=True)
class Paths:
    master: Path = FROZEN / "master.tsv"
    rnafold: Path = FROZEN / "rnafold.tsv"
    rbp_memmap: Path = PROJECT_ROOT / "cache" / "rbp_memmap"
    original_src: Path = ORIGINAL_SRC
    narm_table: Path = NARM / "external_strict_cdhit80.tsv"
    narm_rnafold: Path = NARM / "external_rnafold_41nt.tsv"
    narm_rbp_memmap: Path = NARM_RBP_MEMMAP
    outputs: Path = PROJECT_ROOT / "outputs"


PATHS = Paths()
