# -*- coding: utf-8 -*-
"""Fusion strategies under one roof: the ARGF main method and E1 baselines.

The modality-specific encoders (multi-length sequence, structure GAT, RBP
cross-attention) are reused unchanged from the verified code, so every strategy
starts from identical feature extractors and only the fusion rule differs.
"""
from dataclasses import replace
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .data_builder import _load_original

STRATEGIES = ("argf", "sequence", "early", "late", "static_residual", "cross_attention", "highway")


def build_config(**overrides):
    v4, _ = _load_original()
    cfg = v4.MotifStructV4Config(
        d_model=128,
        gat_layers=2,
        dropout=0.4,
        use_structure=True,
        use_rbp=False,
        use_rbp_positional=True,
        structure_encoder="gat",
        rbp_pos_encoder="attention",
        structure_scale=0.5,
        rbp_pos_scale=0.1,
        gate_init_logit=-2.0,
        rbp_pos_gate_init_logit=-1.5,
        seq_encoder="multi_length",
        node_feature_fields=("paired_flags",),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class ARGFFusionModel(nn.Module):
    def __init__(self, cfg, strategy: str = "argf"):
        super().__init__()
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy}")
        v4, _ = _load_original()
        self.v4 = v4
        self.cfg = cfg
        self.strategy = strategy
        d, c = cfg.d_model, cfg.num_classes
        self.d, self.c = d, c
        # temperature k of the saturated availability anchor (see
        # rbp_availability); varied in the E2c sensitivity analysis
        self.anchor_temperature = 10.0

        # shared encoders
        self.seq_branch = v4.build_sequence_branch(cfg)
        self.struct_branch = v4.StructureOnlyBranch(d, cfg.input_length, cfg.gat_layers, cfg.dropout, cfg.use_position)
        self.rbp_pos_branch = v4.RBPPositionalBranch(
            cfg.rbp_pos_shape[0], cfg.rbp_pos_shape[1], cfg.rbp_pos_shape[2], d, c, cfg.dropout
        )
        self.seq_norm = nn.LayerNorm(d)
        self.struct_norm = nn.LayerNorm(d)
        self.rbp_norm = nn.LayerNorm(d)
        self.seq_head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(d, c))
        self.struct_head = nn.Linear(d, c)

        # ARGF gating components (also used by static_residual)
        self.struct_gate = v4.ClassSpecificStructureGate(d, c, cfg.dropout, cfg.gate_init_logit)
        self.modality_gate = v4.ClassSpecificModalityGate(
            d, c, cfg.dropout, cfg.gate_init_logit, cfg.rbp_pos_gate_init_logit
        )
        self.rbp_evidence_weight = nn.Parameter(torch.randn(c, d) * 0.02)
        self.rbp_evidence_bias = nn.Parameter(torch.zeros(c))
        self.rbp_interaction = nn.Sequential(
            nn.Linear(d * 3, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(cfg.dropout)
        )
        self.rbp_interaction_weight = nn.Parameter(torch.randn(c, d) * 0.02)
        self.rbp_interaction_bias = nn.Parameter(torch.zeros(c))
        self.main_context = nn.Sequential(
            nn.Linear(d * 4, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(cfg.dropout)
        )

        # baseline-specific heads
        if strategy == "early":
            self.early_mlp = nn.Sequential(
                nn.Linear(d * 3, d * 2), nn.GELU(), nn.LayerNorm(d * 2),
                nn.Dropout(cfg.dropout), nn.Linear(d * 2, c),
            )
        if strategy == "late":
            self.rbp_head = nn.Linear(d, c)
        if strategy == "cross_attention":
            self.cross = nn.MultiheadAttention(d, num_heads=4, dropout=cfg.dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(d)
            self.cross_ffn = nn.Sequential(nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d))
            self.cross_ffn_norm = nn.LayerNorm(d)
            self.cross_head = nn.Linear(d, c)
        if strategy == "highway":
            self.highway = nn.Sequential(nn.Linear(d * 3, c), nn.Sigmoid())
            self.highway_transform = nn.Sequential(
                nn.Linear(d * 3, d * 2), nn.GELU(), nn.LayerNorm(d * 2),
                nn.Dropout(cfg.dropout), nn.Linear(d * 2, c),
            )
            self.highway_anchor = nn.Linear(d, c)

    def _encode(self, batch):
        seq = batch["seq"]
        seq_multi = {k: batch[k] for k in ("seq_len_41", "seq_len_101", "seq_len_201") if k in batch}
        seq_out = self.seq_branch(seq, seq_multi)
        z_seq = self.seq_norm(seq_out["z"])
        seq_logits = seq_out["logits"]

        z_struct_raw, _ = self.struct_branch(
            seq, batch["paired_flags"], batch["pair_partner"], batch["struct"], batch["pair_weights"]
        )
        z_struct = self.struct_norm(z_struct_raw)

        h_rbp_cls, rbp_attn = self.rbp_pos_branch(batch["rbp_pos"])
        rbp_pool = h_rbp_cls.mean(dim=1)
        rbp_pool = self.rbp_norm(rbp_pool)
        return z_seq, seq_logits, z_struct, h_rbp_cls, rbp_pool, rbp_attn

    def _interaction(self, a, b):
        return torch.cat([a, b, a * b, torch.abs(a - b)], dim=-1)

    def rbp_availability(self, rbp_pos: torch.Tensor) -> torch.Tensor:
        """Evidence-availability anchor in [0, 1], shape [B, 1].

        Combines a hard availability mask with a saturated soft anchor. Let n
        be the number of observed RBP x bin evidence units (the sum of the
        binary presence channel) and k the anchor temperature:

            anchor = 1{n > 0} * (1 - exp(-n / k)).

        The hard mask makes the gate collapse exactly to zero when no RBP
        evidence is present (e.g. full sensor removal), independent of any
        learned parameter. The saturated soft term gives a smooth, monotone
        response to the amount of evidence while avoiding the over-suppression
        of the raw sparse presence mean, which is tiny even when useful
        evidence is present. At the default k = 10 the anchor exceeds 0.95
        once roughly 30 evidence units are observed.
        """
        presence = rbp_pos[..., 0].float()  # [B, nRBP, nBin]
        n_evidence = presence.sum(dim=(1, 2))  # [B]
        hard_mask = (n_evidence > 0).float()
        soft_anchor = 1.0 - torch.exp(-n_evidence / self.anchor_temperature)
        return (hard_mask * soft_anchor).unsqueeze(-1)  # [B,1]

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        if self.strategy == "sequence":
            seq_multi = {k: batch[k] for k in ("seq_len_41", "seq_len_101", "seq_len_201") if k in batch}
            seq_out = self.seq_branch(batch["seq"], seq_multi)
            logits = self.seq_head(self.seq_norm(seq_out["z"]))
            return {
                "logits": logits, "rbp_pos_attention": None,
                "struct_gate": None, "rbp_gate": None,
            }

        z_seq, seq_logits, z_struct, h_rbp_cls, rbp_pool, rbp_attn = self._encode(batch)
        c, d = self.c, self.d
        struct_gate_out, rbp_gate_out = None, None

        if self.strategy == "early":
            logits = self.early_mlp(torch.cat([z_seq, z_struct, rbp_pool], dim=-1))

        elif self.strategy == "late":
            p_seq = F.softmax(self.seq_head(z_seq), dim=-1)
            p_struct = F.softmax(self.struct_head(z_struct), dim=-1)
            p_rbp = F.softmax(self.rbp_head(rbp_pool), dim=-1)
            logits = torch.log((p_seq + p_struct + p_rbp) / 3.0 + 1e-9)

        elif self.strategy == "cross_attention":
            tokens = torch.stack([z_seq, z_struct, rbp_pool], dim=1)
            attn_out, _ = self.cross(tokens, tokens, tokens, need_weights=False)
            h = self.cross_norm(tokens + attn_out)
            h = self.cross_ffn_norm(h + self.cross_ffn(h))
            logits = self.cross_head(h.mean(dim=1))

        elif self.strategy == "highway":
            merged = torch.cat([z_seq, z_struct, rbp_pool], dim=-1)
            gate = self.highway(merged)
            base = self.highway_anchor(z_seq)
            cand = self.highway_transform(merged)
            logits = gate * cand + (1 - gate) * base

        elif self.strategy == "static_residual":
            with torch.no_grad():
                sg = torch.sigmoid(self.modality_gate.struct_prior).view(1, c)
                rg = torch.sigmoid(self.modality_gate.rbp_prior).view(1, c)
            struct_delta = self.struct_head(z_struct)
            rbp_delta = (
                h_rbp_cls * self.rbp_evidence_weight.view(1, c, -1)
            ).sum(dim=-1) + self.rbp_evidence_bias
            logits = seq_logits + self.cfg.structure_scale * sg * struct_delta
            logits = logits + self.cfg.rbp_pos_scale * rg * rbp_delta

        else:  # argf: full adaptive reliability-gated fusion
            interaction = self._interaction(z_seq, z_struct)
            struct_delta, _ = self.struct_gate(interaction)
            struct_gate = self.modality_gate.structure_gate(z_seq, z_struct)
            struct_gate_out = struct_gate
            struct_contrib = self.cfg.structure_scale * struct_gate * struct_delta
            logits = seq_logits + struct_contrib

            h_main = self.main_context(interaction)
            learned_rbp_gate = self.modality_gate.rbp_gate(h_main, h_rbp_cls)
            rbp_anchor = self.rbp_availability(batch["rbp_pos"])  # [B,1]
            rbp_gate = learned_rbp_gate * rbp_anchor
            rbp_gate_out = rbp_gate
            evidence_delta = (
                h_rbp_cls * self.rbp_evidence_weight.view(1, c, -1)
            ).sum(dim=-1) + self.rbp_evidence_bias
            h_main_cls = h_main.unsqueeze(1).expand(-1, c, -1)
            rbp_inter = torch.cat([h_main_cls, h_rbp_cls, h_main_cls * h_rbp_cls], dim=-1)
            inter_hidden = self.rbp_interaction(rbp_inter)
            interaction_delta = (
                inter_hidden * self.rbp_interaction_weight.view(1, c, -1)
            ).sum(dim=-1) + self.rbp_interaction_bias
            rbp_raw_delta = evidence_delta + interaction_delta
            rbp_contrib = self.cfg.rbp_pos_scale * rbp_gate * rbp_raw_delta
            logits = logits + rbp_contrib

        return {
            "logits": logits,
            "rbp_pos_attention": rbp_attn,
            "struct_gate": struct_gate_out,
            "rbp_gate": rbp_gate_out,
            "rbp_anchor": rbp_anchor if self.strategy == "argf" else None,
            "struct_contribution": struct_contrib if self.strategy == "argf" else None,
            "rbp_contribution": rbp_contrib if self.strategy == "argf" else None,
            "struct_raw_delta": struct_delta if self.strategy == "argf" else None,
            "rbp_raw_delta": rbp_raw_delta if self.strategy == "argf" else None,
        }
