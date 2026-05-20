from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CleanJointConfig
from .fixed_blocks import (
    AttentiveStatsPooling,
    GradientReversal,
    LightConformer1d,
    OSTSConvNeXtBlock1d,
    choose_group_count,
)
from .fixed_fpn1 import SpecBranch as Fpn1SpecBranch
from .fixed_mainline import SpecBranch as MainlineSpecBranch
from emotion_next.raw_ostsa_stageconformer import RawOstsAStageConformerBranch


class _FixedSpecEncoder(nn.Module):
    """Fixed B-only-style encoder: local trunk plus one local distill head."""

    def __init__(self, trunk: nn.Module, cfg: CleanJointConfig):
        super().__init__()
        self.trunk = trunk
        self.distill_head = nn.Sequential(
            nn.LayerNorm(cfg.feat_dim),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.feat_dim, cfg.distill_target_dim),
        )

    def forward(
        self,
        imu_raw: torch.Tensor,
        sample_ids: torch.Tensor | None = None,
        view_ids: torch.Tensor | None = None,
        spec_aug_mask: torch.Tensor | None = None,
        anchor_ids: torch.Tensor | None = None,
    ) -> dict:
        out = self.trunk(
            imu_raw,
            sample_ids=sample_ids,
            view_ids=view_ids,
            spec_aug_mask=spec_aug_mask,
            anchor_ids=anchor_ids,
        )
        feat = out["spec_feat"]
        teacher_emb = self.distill_head(feat)
        return {
            "spec_seq": out["spec_seq"],
            "spec_feat": feat,
            "spec_distill_emb": teacher_emb,
            "view_feat": feat,
            "spec_aux_logits": out["spec_cls"],
            "id_proj": out["spec_rel_proj"],
            "spk_logits": out["spk_logits"],
        }

    @torch.no_grad()
    def preload_spec_cache(self, sample_to_imu: dict[int, object], device: str, batch_size: int = 256) -> int:
        return self.trunk.preload_spec_cache(sample_to_imu, device=device, batch_size=batch_size)


class FixedMainlineEncoder(_FixedSpecEncoder):
    def __init__(self, cfg: CleanJointConfig):
        super().__init__(MainlineSpecBranch(cfg, num_speakers=int(cfg.num_speakers)), cfg)


class FixedFpn1Encoder(_FixedSpecEncoder):
    def __init__(self, cfg: CleanJointConfig):
        super().__init__(Fpn1SpecBranch(cfg, num_speakers=int(cfg.num_speakers)), cfg)


class RawStageconfEncoder(nn.Module):
    """Raw IMU B route adapted to the clean joint branch interface."""

    def __init__(self, cfg: CleanJointConfig):
        super().__init__()
        self.raw = RawOstsAStageConformerBranch(cfg)
        raw_seq_dim = int(getattr(cfg, "rt_ostsa_stageconf_fusion_dim", 192))
        self.seq_proj = (
            nn.Identity()
            if raw_seq_dim == int(cfg.feat_dim)
            else nn.Sequential(
                nn.Conv1d(raw_seq_dim, int(cfg.feat_dim), kernel_size=1, bias=False),
                nn.GroupNorm(choose_group_count(int(cfg.feat_dim)), int(cfg.feat_dim)),
                nn.GELU(),
            )
        )
        hidden = int(getattr(cfg, "rt_spk_head_hidden", 256))
        self.spk_grl = GradientReversal(float(cfg.grl_lambda))
        self.spk_head = (
            nn.Sequential(
                nn.LayerNorm(cfg.feat_dim),
                nn.Linear(cfg.feat_dim, hidden),
                nn.GELU(),
                nn.Dropout(float(getattr(cfg, "rt_head_dropout", cfg.head_dropout))),
                nn.Linear(hidden, int(cfg.num_speakers)),
            )
            if int(cfg.num_speakers) > 0
            else None
        )
        self.rel_head = nn.Sequential(nn.LayerNorm(cfg.feat_dim), nn.Linear(cfg.feat_dim, cfg.proj_dim))

    def forward(
        self,
        imu_raw: torch.Tensor,
        sample_ids: torch.Tensor | None = None,
        view_ids: torch.Tensor | None = None,
        spec_aug_mask: torch.Tensor | None = None,
        anchor_ids: torch.Tensor | None = None,
    ) -> dict:
        del sample_ids, view_ids, spec_aug_mask, anchor_ids
        out = self.raw(imu_raw)
        feat = out["feat"]
        spk_logits = (
            self.spk_head(self.spk_grl(feat))
            if self.spk_head is not None
            else feat.new_zeros(feat.size(0), 0)
        )
        return {
            "spec_seq": self.seq_proj(out["seq"]),
            "spec_feat": feat,
            "spec_distill_emb": out["distill_emb"],
            "view_feat": feat,
            "spec_aux_logits": out["cls_logits"],
            "id_proj": F.normalize(self.rel_head(feat), dim=-1),
            "spk_logits": spk_logits,
        }


class StatsGateFusion(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.a_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim), nn.GELU())
        self.b_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim), nn.GELU())
        self.a_cal = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim),
        )
        self.b_cal = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(12),
            nn.Linear(12, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        nn.init.zeros_(self.a_cal[-1].weight)
        nn.init.zeros_(self.a_cal[-1].bias)
        nn.init.zeros_(self.b_cal[-1].weight)
        nn.init.zeros_(self.b_cal[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    @staticmethod
    def _stats(x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                x.mean(dim=-1, keepdim=True),
                x.std(dim=-1, keepdim=True, unbiased=False),
                x.norm(dim=-1, keepdim=True),
                x.abs().mean(dim=-1, keepdim=True),
            ],
            dim=-1,
        )

    def forward(self, a_feat: torch.Tensor, b_feat: torch.Tensor) -> dict:
        a = self.a_proj(a_feat)
        b = self.b_proj(b_feat)
        a = a + self.a_cal(a)
        b = b + self.b_cal(b)
        gate_in = torch.cat([self._stats(a), self._stats(b), self._stats(a - b)], dim=-1)
        gate = torch.sigmoid(self.gate(gate_in))
        feat = gate * a + (1.0 - gate) * b
        return {
            "fuse_feat": feat,
            "fuse_logits": self.classifier(feat),
            "fuse_gate": gate,
        }


class SimpleFeatGateFusion(nn.Module):
    """Direct feature gate without branch calibration."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        dropout: float,
        project_a: bool = False,
        project_b: bool = False,
        gate_bias: float = -2.0,
    ):
        super().__init__()
        self.a_norm = (
            nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim, bias=False))
            if project_a
            else nn.LayerNorm(feat_dim)
        )
        self.b_norm = (
            nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim, bias=False))
            if project_b
            else nn.LayerNorm(feat_dim)
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        if project_a:
            nn.init.eye_(self.a_norm[-1].weight)
        if project_b:
            nn.init.eye_(self.b_norm[-1].weight)
        nn.init.constant_(self.gate[-1].bias, float(gate_bias))

    def forward(self, a_feat: torch.Tensor, b_feat: torch.Tensor) -> dict:
        a = self.a_norm(a_feat)
        b = self.b_norm(b_feat)
        gate = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        feat = gate * a + (1.0 - gate) * b
        return {
            "fuse_feat": feat,
            "fuse_logits": self.classifier(feat),
            "fuse_gate": gate,
        }


class LogitGateFusion(nn.Module):
    """Learn a sample-level logit ensemble from detached A features and live B features."""

    def __init__(self, feat_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.a_norm = nn.LayerNorm(feat_dim)
        self.b_norm = nn.LayerNorm(feat_dim)
        self.a_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.b_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, a_feat: torch.Tensor, b_feat: torch.Tensor) -> dict:
        a = self.a_norm(a_feat)
        b = self.b_norm(b_feat)
        a_logits = self.a_head(a)
        b_logits = self.b_head(b)
        gate = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        fuse_logits = gate * a_logits + (1.0 - gate) * b_logits
        fuse_feat = gate * a + (1.0 - gate) * b
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": fuse_logits,
            "fuse_gate": gate,
            "a_logits": a_logits,
            "b_logits": b_logits,
        }


class BQueryASeqFusion(nn.Module):
    """B-dominant sequence fusion: B tokens query pooled A tokens."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        seq_len: int,
        dropout: float,
        drop_path: float,
        head_dropout: float,
        a_seq_len: int | None = None,
        b_seq_len: int | None = None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.a_seq_len = int(a_seq_len or seq_len)
        self.b_seq_len = int(b_seq_len or seq_len)
        groups = choose_group_count(feat_dim)
        self.a_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.b_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.a_pos = nn.Parameter(torch.zeros(1, feat_dim, self.a_seq_len))
        self.b_pos = nn.Parameter(torch.zeros(1, feat_dim, self.b_seq_len))
        self.q_norm = nn.LayerNorm(feat_dim)
        self.kv_norm = nn.LayerNorm(feat_dim)
        self.cross = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.local = OSTSConvNeXtBlock1d(
            feat_dim,
            kernels=(3, 7, 15),
            dilations=(1, 2, 3),
            dropout=dropout,
            drop_path=drop_path,
        )
        self.pool = AttentiveStatsPooling(feat_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _to_seq_len(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.size(-1) == seq_len:
            return x
        return F.adaptive_avg_pool1d(x, seq_len)

    def forward(self, a_seq: torch.Tensor, b_seq: torch.Tensor) -> dict:
        a = self.a_proj(self._to_seq_len(a_seq, self.a_seq_len)) + self.a_pos
        b = self.b_proj(self._to_seq_len(b_seq, self.b_seq_len)) + self.b_pos

        b_tokens = b.transpose(1, 2)
        a_tokens = a.transpose(1, 2)
        ctx, _ = self.cross(
            self.q_norm(b_tokens),
            self.kv_norm(a_tokens),
            self.kv_norm(a_tokens),
            need_weights=False,
        )
        fused_tokens = b_tokens + ctx
        fused_seq = self.local(fused_tokens.transpose(1, 2))
        fuse_feat = self.readout(self.pool(fused_seq))
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": self.classifier(fuse_feat),
            "fuse_gate": fused_seq.new_zeros(fused_seq.size(0), 1, fused_seq.size(-1)),
        }


def _make_seq_local_block(
    feat_dim: int,
    dropout: float,
    drop_path: float,
    local_kind: str,
    res_scale_init: float,
) -> nn.Module:
    local_kind = str(local_kind).lower()
    if local_kind == "none":
        return nn.Identity()
    if local_kind == "light":
        return LightLocalBlock1d(
            feat_dim,
            kernels=(3, 7, 15),
            dropout=dropout,
            res_scale_init=res_scale_init,
        )
    if local_kind == "osts":
        return OSTSConvNeXtBlock1d(
            feat_dim,
            kernels=(3, 7, 15),
            dilations=(1, 1, 1),
            dropout=dropout,
            drop_path=drop_path,
        )
    if local_kind == "conformer":
        return LightConformer1d(
            dim=feat_dim,
            heads=4,
            ff_dim=feat_dim * 2,
            conv_kernel=15,
            dropout=dropout,
            drop_path=drop_path,
        )
    if local_kind in {"osts_conformer", "osts+conformer", "both"}:
        return nn.Sequential(
            OSTSConvNeXtBlock1d(
                feat_dim,
                kernels=(3, 7, 15),
                dilations=(1, 1, 1),
                dropout=dropout,
                drop_path=drop_path,
            ),
            LightConformer1d(
                dim=feat_dim,
                heads=4,
                ff_dim=feat_dim * 2,
                conv_kernel=15,
                dropout=dropout,
                drop_path=drop_path,
            ),
        )
    raise ValueError(f"Unsupported fusion_local_kind={local_kind!r}")


class AQueryBRawSeqFusion(nn.Module):
    """A-dominant sequence fusion: strong A/spec tokens query raw B tokens."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        seq_len: int,
        dropout: float,
        drop_path: float,
        head_dropout: float,
        gate_bias: float,
        local_kind: str,
        local_res_scale_init: float,
        a_seq_len: int | None = None,
        b_seq_len: int | None = None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.a_seq_len = int(a_seq_len or seq_len)
        self.b_seq_len = int(b_seq_len or seq_len)
        groups = choose_group_count(feat_dim)
        self.a_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.b_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.a_pos = nn.Parameter(torch.zeros(1, feat_dim, self.a_seq_len))
        self.b_pos = nn.Parameter(torch.zeros(1, feat_dim, self.b_seq_len))
        self.q_norm = nn.LayerNorm(feat_dim)
        self.kv_norm = nn.LayerNorm(feat_dim)
        self.cross = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.local = _make_seq_local_block(
            feat_dim=feat_dim,
            dropout=dropout,
            drop_path=drop_path,
            local_kind=local_kind,
            res_scale_init=local_res_scale_init,
        )
        self.pool = AttentiveStatsPooling(feat_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _to_seq_len(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.size(-1) == seq_len:
            return x
        return F.adaptive_avg_pool1d(x, seq_len)

    def forward(self, a_seq: torch.Tensor, b_seq: torch.Tensor) -> dict:
        a = self.a_proj(self._to_seq_len(a_seq, self.a_seq_len)) + self.a_pos
        b = self.b_proj(self._to_seq_len(b_seq, self.b_seq_len)) + self.b_pos

        a_tokens = a.transpose(1, 2)
        b_tokens = b.transpose(1, 2)
        ctx, _ = self.cross(
            self.q_norm(a_tokens),
            self.kv_norm(b_tokens),
            self.kv_norm(b_tokens),
            need_weights=False,
        )
        fused_tokens = a_tokens + ctx
        fused_seq = self.local(fused_tokens.transpose(1, 2))
        fuse_feat = self.readout(self.pool(fused_seq))
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": self.classifier(fuse_feat),
            "fuse_gate": fused_seq.new_zeros(fused_seq.size(0), 1, fused_seq.size(-1)),
        }


class BiCrossDirectSeqFusion(nn.Module):
    """Bidirectional A/B cross-attention, then direct ASP pooling."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        seq_len: int,
        dropout: float,
        head_dropout: float,
        a_seq_len: int | None = None,
        b_seq_len: int | None = None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.a_seq_len = int(a_seq_len or seq_len)
        self.b_seq_len = int(b_seq_len or seq_len)
        groups = choose_group_count(feat_dim)
        self.a_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.b_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.a_pos = nn.Parameter(torch.zeros(1, feat_dim, self.a_seq_len))
        self.b_pos = nn.Parameter(torch.zeros(1, feat_dim, self.b_seq_len))
        self.a_q_norm = nn.LayerNorm(feat_dim)
        self.a_kv_norm = nn.LayerNorm(feat_dim)
        self.b_q_norm = nn.LayerNorm(feat_dim)
        self.b_kv_norm = nn.LayerNorm(feat_dim)
        self.a_query_b = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.b_query_a = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.ctx_drop = nn.Dropout(dropout)
        self.merge = nn.Sequential(
            nn.Conv1d(feat_dim * 2, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pool = AttentiveStatsPooling(feat_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _to_seq_len(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.size(-1) == seq_len:
            return x
        return F.adaptive_avg_pool1d(x, seq_len)

    def forward(self, a_seq: torch.Tensor, b_seq: torch.Tensor) -> dict:
        a = self.a_proj(self._to_seq_len(a_seq, self.a_seq_len)) + self.a_pos
        b = self.b_proj(self._to_seq_len(b_seq, self.b_seq_len)) + self.b_pos
        a_tokens = a.transpose(1, 2)
        b_tokens = b.transpose(1, 2)

        a_ctx, _ = self.a_query_b(
            self.a_q_norm(a_tokens),
            self.b_kv_norm(b_tokens),
            self.b_kv_norm(b_tokens),
            need_weights=False,
        )
        b_ctx, _ = self.b_query_a(
            self.b_q_norm(b_tokens),
            self.a_kv_norm(a_tokens),
            self.a_kv_norm(a_tokens),
            need_weights=False,
        )
        a_fused = a_tokens + self.ctx_drop(a_ctx)
        b_fused = b_tokens + self.ctx_drop(b_ctx)
        if a_fused.size(1) != b_fused.size(1):
            b_fused = F.adaptive_avg_pool1d(b_fused.transpose(1, 2), a_fused.size(1)).transpose(1, 2)
        fused_seq = self.merge(torch.cat([a_fused.transpose(1, 2), b_fused.transpose(1, 2)], dim=1))
        fuse_feat = self.readout(self.pool(fused_seq))
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": self.classifier(fuse_feat),
            "fuse_gate": fused_seq.new_zeros(fused_seq.size(0), 1, fused_seq.size(-1)),
        }


class SeqConcatConvFusion(nn.Module):
    """Direct A/B sequence concat followed by a compact 1D OSTS tail."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        seq_len: int,
        dropout: float,
        drop_path: float,
        head_dropout: float,
        blocks: int,
        hidden_dim: int,
        a_seq_len: int | None = None,
        b_seq_len: int | None = None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.a_seq_len = int(a_seq_len or seq_len)
        self.b_seq_len = int(b_seq_len or seq_len)
        hidden_dim = int(hidden_dim or feat_dim)
        groups_in = choose_group_count(feat_dim * 2)
        groups_hidden = choose_group_count(hidden_dim)
        self.input_norm = nn.GroupNorm(groups_in, feat_dim * 2)
        self.proj = nn.Sequential(
            nn.Conv1d(feat_dim * 2, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups_hidden, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[
                OSTSConvNeXtBlock1d(
                    hidden_dim,
                    kernels=(3, 7, 15),
                    dilations=(1, 2, 3),
                    dropout=dropout,
                    drop_path=drop_path,
                )
                for _ in range(max(int(blocks), 0))
            ]
        )
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _to_seq_len(x: torch.Tensor, seq_len: int) -> torch.Tensor:
        if x.size(-1) == seq_len:
            return x
        if x.size(-1) == 157 and seq_len == 78:
            return F.avg_pool1d(x[..., :156], kernel_size=2, stride=2)
        return F.adaptive_avg_pool1d(x, seq_len)

    def forward(self, a_seq: torch.Tensor, b_seq: torch.Tensor) -> dict:
        a = self._to_seq_len(a_seq, self.a_seq_len)
        b = self._to_seq_len(b_seq, self.b_seq_len)
        if a.size(-1) != b.size(-1):
            b = self._to_seq_len(b, a.size(-1))
        fused_seq = self.proj(self.input_norm(torch.cat([a, b], dim=1)))
        fused_seq = self.blocks(fused_seq)
        fuse_feat = self.readout(self.pool(fused_seq))
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": self.classifier(fuse_feat),
            "fuse_gate": fused_seq.new_zeros(fused_seq.size(0), 1, fused_seq.size(-1)),
        }


class LightLocalBlock1d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernels: tuple[int, ...],
        dropout: float,
        res_scale_init: float,
    ):
        super().__init__()
        groups = choose_group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel,
                    padding=kernel // 2,
                    groups=channels,
                    bias=False,
                )
                for kernel in kernels
            ]
        )
        self.mix = nn.Sequential(
            nn.Conv1d(channels * len(kernels), channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, channels * 2, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels * 2, channels, kernel_size=1, bias=False),
            nn.Dropout(dropout),
        )
        self.scale1 = nn.Parameter(torch.full((1, channels, 1), float(res_scale_init)))
        self.scale2 = nn.Parameter(torch.full((1, channels, 1), float(res_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = self.mix(torch.cat([branch(self.norm1(x)) for branch in self.branches], dim=1))
        x = x + self.scale1 * mixed
        return x + self.scale2 * self.ffn(self.norm2(x))


class BQueryAPatternSeqFusion(nn.Module):
    """B keeps the time axis; A is compressed into stable pattern tokens."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        seq_len: int,
        pattern_tokens: int,
        dropout: float,
        drop_path: float,
        head_dropout: float,
        gate_bias: float,
        local_kind: str,
        local_res_scale_init: float,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pattern_tokens = int(pattern_tokens)
        groups = choose_group_count(feat_dim)
        self.a_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.b_proj = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim, kernel_size=1, bias=False),
            nn.GroupNorm(groups, feat_dim),
            nn.GELU(),
        )
        self.a_pos = nn.Parameter(torch.zeros(1, feat_dim, self.pattern_tokens))
        self.b_pos = nn.Parameter(torch.zeros(1, feat_dim, self.seq_len))
        self.q_norm = nn.LayerNorm(feat_dim)
        self.kv_norm = nn.LayerNorm(feat_dim)
        self.cross = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        local_kind = str(local_kind).lower()
        if local_kind == "none":
            self.local = nn.Identity()
        elif local_kind == "light":
            self.local = LightLocalBlock1d(
                feat_dim,
                kernels=(3, 7, 15),
                dropout=dropout,
                res_scale_init=local_res_scale_init,
            )
        elif local_kind == "osts":
            self.local = OSTSConvNeXtBlock1d(
                feat_dim,
                kernels=(3, 7, 15),
                dilations=(1, 1, 1),
                dropout=dropout,
                drop_path=drop_path,
            )
        else:
            raise ValueError(f"Unsupported fusion_local_kind={local_kind!r}")
        self.pool = AttentiveStatsPooling(feat_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, feat_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _pool(x: torch.Tensor, size: int) -> torch.Tensor:
        if x.size(-1) == size:
            return x
        return F.adaptive_avg_pool1d(x, size)

    def forward(self, a_seq: torch.Tensor, b_seq: torch.Tensor) -> dict:
        a = self.a_proj(self._pool(a_seq, self.pattern_tokens)) + self.a_pos
        b = self.b_proj(self._pool(b_seq, self.seq_len)) + self.b_pos
        b_tokens = b.transpose(1, 2)
        a_tokens = a.transpose(1, 2)
        ctx, _ = self.cross(
            self.q_norm(b_tokens),
            self.kv_norm(a_tokens),
            self.kv_norm(a_tokens),
            need_weights=False,
        )
        fused_tokens = b_tokens + ctx
        fused_seq = self.local(fused_tokens.transpose(1, 2))
        fuse_feat = self.readout(self.pool(fused_seq))
        return {
            "fuse_feat": fuse_feat,
            "fuse_logits": self.classifier(fuse_feat),
            "fuse_gate": fused_seq.new_zeros(fused_seq.size(0), 1, fused_seq.size(-1)),
        }


class CleanJointModel(nn.Module):
    """Fixed clean joint: A=mainline distill route, B=spec FPN1 or raw route."""

    def __init__(self, cfg: CleanJointConfig):
        super().__init__()
        self.cfg = cfg
        self.a_init_report: dict[str, object] = {}
        self.b_init_report: dict[str, object] = {}
        self.a = FixedMainlineEncoder(cfg)
        b_encoder_type = str(getattr(cfg, "b_encoder_type", "fpn1")).lower()
        if b_encoder_type in {"fpn1", "spec_fpn1", "spec"}:
            self.b = FixedFpn1Encoder(cfg)
        elif b_encoder_type in {"raw", "raw_stageconf", "stageconf"}:
            self.b = RawStageconfEncoder(cfg)
        else:
            raise ValueError(f"Unsupported b_encoder_type={cfg.b_encoder_type!r}")
        self._maybe_load_a_init(cfg)
        self._maybe_load_b_init(cfg)
        if bool(cfg.freeze_a):
            self.a.requires_grad_(False)
        fusion_type = str(cfg.fusion_type).lower()
        if fusion_type == "seq_bquerya":
            a_seq_len = int(cfg.fusion_a_seq_len or cfg.fusion_seq_len)
            b_seq_len = int(cfg.fusion_b_seq_len or cfg.fusion_seq_len)
            self.fusion = BQueryASeqFusion(
                cfg.feat_dim,
                cfg.num_classes,
                seq_len=cfg.fusion_seq_len,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path,
                head_dropout=cfg.head_dropout,
                a_seq_len=a_seq_len,
                b_seq_len=b_seq_len,
            )
        elif fusion_type in {"seq_aqueryb", "seq_aqueryb_raw", "seq_a_query_b"}:
            a_seq_len = int(cfg.fusion_a_seq_len or cfg.fusion_seq_len)
            b_seq_len = int(cfg.fusion_b_seq_len or cfg.fusion_seq_len)
            self.fusion = AQueryBRawSeqFusion(
                cfg.feat_dim,
                cfg.num_classes,
                seq_len=cfg.fusion_seq_len,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path,
                head_dropout=cfg.head_dropout,
                gate_bias=cfg.fusion_gate_bias,
                local_kind=cfg.fusion_local_kind,
                local_res_scale_init=cfg.fusion_local_res_scale_init,
                a_seq_len=a_seq_len,
                b_seq_len=b_seq_len,
            )
        elif fusion_type in {"seq_bicross_direct", "seq_bidir_cross", "seq_bicross"}:
            a_seq_len = int(cfg.fusion_a_seq_len or cfg.fusion_seq_len)
            b_seq_len = int(cfg.fusion_b_seq_len or cfg.fusion_seq_len)
            self.fusion = BiCrossDirectSeqFusion(
                cfg.feat_dim,
                cfg.num_classes,
                seq_len=cfg.fusion_seq_len,
                dropout=cfg.dropout,
                head_dropout=cfg.head_dropout,
                a_seq_len=a_seq_len,
                b_seq_len=b_seq_len,
            )
        elif fusion_type in {"seq_concat_conv", "seq_concat", "seq_direct_concat"}:
            a_seq_len = int(cfg.fusion_a_seq_len or cfg.fusion_seq_len)
            b_seq_len = int(cfg.fusion_b_seq_len or cfg.fusion_seq_len)
            self.fusion = SeqConcatConvFusion(
                cfg.feat_dim,
                cfg.num_classes,
                seq_len=cfg.fusion_seq_len,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path,
                head_dropout=cfg.head_dropout,
                blocks=int(getattr(cfg, "fusion_concat_blocks", 1)),
                hidden_dim=int(getattr(cfg, "fusion_concat_hidden_dim", cfg.feat_dim)),
                a_seq_len=a_seq_len,
                b_seq_len=b_seq_len,
            )
        elif fusion_type == "seq_pattern":
            self.fusion = BQueryAPatternSeqFusion(
                cfg.feat_dim,
                cfg.num_classes,
                seq_len=cfg.fusion_seq_len,
                pattern_tokens=cfg.fusion_pattern_tokens,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path,
                head_dropout=cfg.head_dropout,
                gate_bias=cfg.fusion_gate_bias,
                local_kind=cfg.fusion_local_kind,
                local_res_scale_init=cfg.fusion_local_res_scale_init,
            )
        elif fusion_type in {"feat_gate", "feat_gate_aproj", "feat_gate_abproj"}:
            self.fusion = SimpleFeatGateFusion(
                cfg.feat_dim,
                cfg.num_classes,
                dropout=cfg.head_dropout,
                project_a=fusion_type in {"feat_gate_aproj", "feat_gate_abproj"},
                project_b=fusion_type == "feat_gate_abproj",
                gate_bias=cfg.fusion_gate_bias,
            )
        elif fusion_type == "logit_gate_aprobe":
            self.fusion = LogitGateFusion(cfg.feat_dim, cfg.num_classes, dropout=cfg.head_dropout)
        else:
            raise ValueError(f"Unsupported fusion_type={cfg.fusion_type!r}")

    def train(self, mode: bool = True):
        super().train(mode)
        if bool(self.cfg.freeze_a):
            self.a.eval()
        return self

    def _resolve_a_init_path(self, cfg: CleanJointConfig) -> Path:
        run = Path(str(cfg.a_init_run))
        if run.suffix:
            candidates = [run]
        else:
            candidates = [run / str(cfg.a_init_ckpt)]
        if not run.is_absolute():
            candidates.extend(
                [
                    cfg.project_root / candidates[0],
                    cfg.project_root / "checkpoints" / "emotion_next_bonly" / run / str(cfg.a_init_ckpt),
                ]
            )
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"A init checkpoint not found from a_init_run={cfg.a_init_run!r}")

    def _resolve_b_init_path(self, cfg: CleanJointConfig) -> Path:
        run = Path(str(getattr(cfg, "b_init_run", "")))
        if run.suffix:
            candidates = [run]
        else:
            candidates = [run / str(getattr(cfg, "b_init_ckpt", "best_probe.pt"))]
        if not run.is_absolute():
            candidates.extend(
                [
                    cfg.project_root / candidates[0],
                    cfg.project_root / "checkpoints" / "emotion_next_bonly" / run / str(getattr(cfg, "b_init_ckpt", "best_probe.pt")),
                ]
            )
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"B init checkpoint not found from b_init_run={getattr(cfg, 'b_init_run', '')!r}")

    @staticmethod
    def _load_fixed_spec_encoder_init(encoder: nn.Module, ckpt_path: Path) -> dict[str, object]:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model", ckpt)
        trunk_state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
        head_state = {k[len("distill_head."):]: v for k, v in state.items() if k.startswith("distill_head.")}
        if not trunk_state:
            raise RuntimeError(f"No model.* trunk weights found in checkpoint: {ckpt_path}")
        encoder.trunk.load_state_dict(trunk_state, strict=True)
        if head_state and hasattr(encoder, "distill_head"):
            encoder.distill_head.load_state_dict(head_state, strict=True)
        return {
            "path": str(ckpt_path),
            "trunk_keys": len(trunk_state),
            "distill_head_keys": len(head_state),
        }

    def _maybe_load_a_init(self, cfg: CleanJointConfig) -> None:
        if not str(cfg.a_init_run).strip():
            return
        ckpt_path = self._resolve_a_init_path(cfg)
        self.a_init_report = self._load_fixed_spec_encoder_init(self.a, ckpt_path)

    def _maybe_load_b_init(self, cfg: CleanJointConfig) -> None:
        if not str(getattr(cfg, "b_init_run", "")).strip():
            return
        if not isinstance(self.b, _FixedSpecEncoder):
            raise RuntimeError("b_init_run currently supports fixed spec B encoders only")
        ckpt_path = self._resolve_b_init_path(cfg)
        self.b_init_report = self._load_fixed_spec_encoder_init(self.b, ckpt_path)

    def _build_shared_spec_aug_mask(
        self,
        batch_size: int,
        view_ids: torch.Tensor | None,
        anchor_ids: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not self.training or not bool(self.cfg.shared_spec_aug_masks):
            return None
        if not (bool(self.cfg.a_enable_spec_aug) or bool(self.cfg.b_enable_spec_aug)):
            return None

        active = torch.ones(batch_size, device=device, dtype=torch.bool)
        if bool(self.cfg.spec_aug_nonclean_only) and view_ids is not None:
            targets = tuple(int(v) for v in self.cfg.spec_aug_view_ids)
            if targets:
                active = torch.zeros(batch_size, device=device, dtype=torch.bool)
                for target in targets:
                    active |= view_ids == target
            else:
                active = view_ids != 0
        if not bool(active.any().item()):
            return None

        freq_bins = int(self.cfg.stft_n_fft) // 2 + 1
        steps = int(self.cfg.segment_len) // int(self.cfg.stft_hop) + 1
        mask = torch.zeros(batch_size, 1, freq_bins, steps, device=device, dtype=torch.bool)

        def fill_one(index_mask: torch.Tensor) -> None:
            time_width = min(int(self.cfg.spec_time_mask_width), max(steps - 1, 1))
            freq_width = min(int(self.cfg.spec_freq_mask_width), max(freq_bins - 1, 1))
            one = torch.zeros(1, 1, freq_bins, steps, device=device, dtype=torch.bool)
            for _ in range(int(self.cfg.spec_time_mask_count)):
                if time_width <= 0 or torch.rand((), device=device).item() > float(self.cfg.spec_time_mask_prob):
                    continue
                width = int(torch.randint(1, time_width + 1, (1,), device=device).item())
                start = int(torch.randint(0, max(steps - width + 1, 1), (1,), device=device).item())
                one[:, :, :, start:start + width] = True
            for _ in range(int(self.cfg.spec_freq_mask_count)):
                if freq_width <= 0 or torch.rand((), device=device).item() > float(self.cfg.spec_freq_mask_prob):
                    continue
                width = int(torch.randint(1, freq_width + 1, (1,), device=device).item())
                start = int(torch.randint(0, max(freq_bins - width + 1, 1), (1,), device=device).item())
                one[:, :, start:start + width, :] = True
            mask[index_mask] = one.expand(int(index_mask.sum().item()), -1, -1, -1)

        if anchor_ids is None:
            for batch_idx in torch.nonzero(active, as_tuple=False).flatten():
                fill_one(torch.arange(batch_size, device=device) == batch_idx)
        else:
            anchors = anchor_ids.detach().to(device=device)
            for anchor in torch.unique(anchors):
                member = (anchors == anchor) & active
                if bool(member.any().item()):
                    fill_one(member)
        return mask

    def _branch_dropout(self, a_feat: torch.Tensor, b_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            return a_feat, b_feat
        r = torch.rand((), device=a_feat.device).item()
        if r < self.cfg.branch_keep_both:
            return a_feat, b_feat
        if r < self.cfg.branch_keep_both + self.cfg.branch_drop_a:
            return torch.zeros_like(a_feat), b_feat
        return a_feat, torch.zeros_like(b_feat)

    def forward(self, batch: dict) -> dict:
        imu_raw = batch["imu_raw"]
        view_ids = batch.get("view_id")
        anchor_ids = batch.get("anchor_id")
        sample_ids = None if self.training else anchor_ids
        spec_aug_mask = self._build_shared_spec_aug_mask(imu_raw.size(0), view_ids, anchor_ids, imu_raw.device)
        if bool(self.cfg.freeze_a):
            with torch.no_grad():
                a_out = self.a(
                    imu_raw,
                    sample_ids=sample_ids,
                    view_ids=view_ids,
                    spec_aug_mask=spec_aug_mask,
                    anchor_ids=anchor_ids,
                )
        else:
            a_out = self.a(
                imu_raw,
                sample_ids=sample_ids,
                view_ids=view_ids,
                spec_aug_mask=spec_aug_mask,
                anchor_ids=anchor_ids,
            )
        b_out = self.b(
            imu_raw,
            sample_ids=sample_ids,
            view_ids=view_ids,
            spec_aug_mask=spec_aug_mask,
            anchor_ids=anchor_ids,
        )
        fusion_type = str(self.cfg.fusion_type).lower()
        if fusion_type in {"feat_gate", "feat_gate_aproj", "feat_gate_abproj", "logit_gate_aprobe"}:
            a_feat = a_out["spec_feat"].detach() if self.cfg.detach_fuse_a else a_out["spec_feat"]
            b_feat = b_out["spec_feat"].detach() if self.cfg.detach_fuse_b else b_out["spec_feat"]
            a_feat, b_feat = self._branch_dropout(a_feat, b_feat)
            fuse = self.fusion(a_feat, b_feat)
            if fusion_type == "logit_gate_aprobe":
                a_out = {**a_out, "spec_aux_logits": fuse["a_logits"]}
                b_out = {**b_out, "spec_aux_logits": fuse["b_logits"]}
        else:
            a_seq = a_out["spec_seq"].detach() if self.cfg.detach_fuse_a else a_out["spec_seq"]
            b_seq = b_out["spec_seq"].detach() if self.cfg.detach_fuse_b else b_out["spec_seq"]
            a_seq, b_seq = self._branch_dropout(a_seq, b_seq)
            fuse = self.fusion(a_seq, b_seq)
        return {
            "a": a_out,
            "b": b_out,
            **fuse,
        }

    @torch.no_grad()
    def preload_a_spec_cache(self, sample_to_imu: dict[int, object], device: str, batch_size: int = 256) -> int:
        return self.a.preload_spec_cache(sample_to_imu, device=device, batch_size=batch_size)

    @torch.no_grad()
    def preload_b_spec_cache(self, sample_to_imu: dict[int, object], device: str, batch_size: int = 256) -> int:
        if hasattr(self.b, "preload_spec_cache"):
            return self.b.preload_spec_cache(sample_to_imu, device=device, batch_size=batch_size)
        return 0
