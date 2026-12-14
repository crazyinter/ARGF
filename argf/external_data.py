# -*- coding: utf-8 -*-
"""Build the external NaRMBench test set under the internal 12-class space.

External rows carry no class_index and use the symbols 'Ψ' and 'I'; they are
mapped onto the internal class names (Y, AtoI) and assigned internal class
indices so the frozen 12-class model can score them directly.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

from torch.utils.data import DataLoader

from .data_builder import _load_original
from .paths import PATHS

# external symbol -> internal class name
EXTERNAL_MOD_MAP = {"Ψ": "Y", "I": "AtoI"}
EXTERNAL_SEQ_COLS = ("sequence_41", "sequence_101", "sequence_201")


@dataclass
class ExternalBundle:
    loader: DataLoader
    class_names: List[str]
    rbp_pos_shape: Tuple[int, int, int]
    site_ids: List[str]
    cluster_ids: List[str]
    original_modules: Tuple


def _standardize_rows(rows, class_to_id):
    out = []
    for r in rows:
        r = dict(r)
        mod = EXTERNAL_MOD_MAP.get(r["mod_type"], r["mod_type"])
        if mod not in class_to_id:
            continue
        r["mod_type"] = mod
        r["class_index"] = str(class_to_id[mod])
        out.append(r)
    return out


def build_external_loader(batch_size: int = 256) -> ExternalBundle:
    v4, base = _load_original()
    # internal 12-class space so the frozen model output aligns
    internal_rows = base.read_tsv(PATHS.master)
    class_names = base.infer_class_names(internal_rows, "")
    base.configure_classes(class_names)

    rows = base.read_tsv(PATHS.narm_table)
    rows = _standardize_rows(rows, base.CLASS_TO_ID)
    fold_by_id = base.load_rnafold(PATHS.narm_rnafold)

    rbp_pos_by_id, rbp_pos_shape, _ = v4.load_rbp_positional_features(
        str(PATHS.narm_rbp_memmap)
    )

    dataset = v4.RMBaseFusionMultiLengthPositionalDataset(
        rows,
        fold_by_id=fold_by_id,
        input_length=41,
        sequence_column="sequence_41",
        rbp_pos_by_id=rbp_pos_by_id,
        rbp_pos_shape=rbp_pos_shape,
        disable_pair_edges=True,
        seed=42,
        multi_length_columns=EXTERNAL_SEQ_COLS,
        multi_length_lengths=(41, 101, 201),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=v4.collate_batch_v4, num_workers=0,
    )
    return ExternalBundle(
        loader=loader,
        class_names=list(class_names),
        rbp_pos_shape=tuple(rbp_pos_shape),
        site_ids=[r["site_id"] for r in rows],
        cluster_ids=[r.get("external_cluster_id", "") for r in rows],
        original_modules=(v4, base),
    )
