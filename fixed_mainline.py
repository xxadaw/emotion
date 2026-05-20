from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CleanJointConfig
from .fixed_blocks import (
    AttentiveStatsPooling,
    ConvNeXt2DBlock,
    CrossScaleRefineBlock,
    FreqDownsample,
    FreqProject,
    FreqTemporalBlock,
    GradientReversal,
    LateBandBridge,
    LightConformer1d,
    OSTSConvNeXtBlock1d,
    PatchMergeDownsample,
    SSN,
    choose_group_count,
)
from .fixed_spec_base import FixedSpecBase


class SpecBranch(FixedSpecBase):
    """Fixed A route: v1hybridf_patchmerge_s1 mainline trunk."""

    F_S1 = 32
    F_S2 = 16
    F_S3 = 8

    def __init__(self, cfg: CleanJointConfig, num_speakers: int = 0):
        super().__init__(cfg, enable_spec_aug=bool(cfg.a_enable_spec_aug))
        stem_ch, s1_ch, s2_ch, s3_ch = 64, 96, 144, 192
        fuse_ch = 256
        bridge_ch = 256
        dp_rates = torch.linspace(0.0, float(cfg.drop_path), steps=12).tolist()

        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_ch, kernel_size=(7, 3), padding=(3, 1), bias=False),
            SSN(num_subbands=5, channels=stem_ch),
            nn.GroupNorm(choose_group_count(stem_ch), stem_ch),
            nn.GELU(),
            nn.Dropout2d(float(cfg.input_dropout)),
        )

        self.stage1_down = PatchMergeDownsample(stem_ch, s1_ch)
        self.stage1 = nn.Sequential(
            ConvNeXt2DBlock(s1_ch, kernel_size=5, expansion=4, dropout=cfg.dropout, drop_path=dp_rates[0]),
            ConvNeXt2DBlock(s1_ch, kernel_size=5, expansion=4, dropout=cfg.dropout, drop_path=dp_rates[1]),
        )
        self.stage2_down = FreqDownsample(s1_ch, s2_ch)
        self.stage2 = nn.Sequential(
            FreqTemporalBlock(s2_ch, freq_bins=self.F_S2, heads=2, time_kernel=15, expansion=3, dropout=cfg.dropout, drop_path=dp_rates[2]),
            FreqTemporalBlock(s2_ch, freq_bins=self.F_S2, heads=2, time_kernel=15, expansion=3, dropout=cfg.dropout, drop_path=dp_rates[3]),
        )
        self.stage3_down = FreqDownsample(s2_ch, s3_ch)
        self.stage3 = nn.Sequential(
            FreqTemporalBlock(s3_ch, freq_bins=self.F_S3, heads=2, time_kernel=15, expansion=3, dropout=cfg.dropout, drop_path=dp_rates[4]),
            FreqTemporalBlock(s3_ch, freq_bins=self.F_S3, heads=2, time_kernel=15, expansion=3, dropout=cfg.dropout, drop_path=dp_rates[5]),
        )

        self.align_s1 = nn.Sequential(FreqDownsample(s1_ch, s1_ch), FreqDownsample(s1_ch, s1_ch))
        self.align_s2 = FreqDownsample(s2_ch, s2_ch)
        self.align_s3 = FreqProject(s3_ch, s3_ch)
        self.proj_s1 = FreqProject(s1_ch, s3_ch)
        self.proj_s1_to_s2 = FreqProject(s1_ch, s2_ch)
        self.proj_s2 = FreqProject(s2_ch, s3_ch)
        self.fuse_refine23 = CrossScaleRefineBlock(s2_ch, dropout=cfg.dropout, drop_path=dp_rates[6])
        self.fuse_refine31 = CrossScaleRefineBlock(s3_ch, dropout=cfg.dropout, drop_path=dp_rates[7])
        self.fuse2d = nn.Sequential(
            nn.Conv2d(s3_ch * 3, fuse_ch, kernel_size=1, bias=False),
            nn.GroupNorm(choose_group_count(fuse_ch), fuse_ch),
            nn.GELU(),
        )
        self.fuse_block1 = FreqTemporalBlock(
            fuse_ch,
            freq_bins=self.F_S3,
            heads=2,
            time_kernel=15,
            expansion=3,
            dropout=cfg.dropout,
            drop_path=dp_rates[8],
        )
        self.fuse_block2 = FreqTemporalBlock(
            fuse_ch,
            freq_bins=self.F_S3,
            heads=2,
            time_kernel=15,
            expansion=3,
            dropout=cfg.dropout,
            drop_path=dp_rates[9],
        )

        self.bridge = LateBandBridge(fuse_ch, freq_bins=self.F_S3, band_tokens=4, out_ch=bridge_ch)
        self.temporal_block = OSTSConvNeXtBlock1d(
            bridge_ch,
            kernels=(3, 7, 15),
            dilations=(1, 2, 3),
            dropout=cfg.dropout,
            drop_path=dp_rates[10],
        )
        self.temporal_global = LightConformer1d(
            dim=bridge_ch,
            heads=4,
            ff_dim=bridge_ch * 2,
            conv_kernel=15,
            dropout=cfg.dropout,
            drop_path=dp_rates[11],
        )
        self.pool = AttentiveStatsPooling(bridge_ch)
        self.readout = nn.Sequential(
            nn.LayerNorm(bridge_ch * 2),
            nn.Linear(bridge_ch * 2, cfg.feat_dim),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
        )
        self.cls_head = nn.Linear(cfg.feat_dim, cfg.num_classes)
        self.rel_head = nn.Sequential(nn.LayerNorm(cfg.feat_dim), nn.Linear(cfg.feat_dim, cfg.proj_dim))
        self.spk_grl = GradientReversal(cfg.grl_lambda)
        self.spk_head = (
            nn.Sequential(
                nn.LayerNorm(cfg.feat_dim),
                nn.Linear(cfg.feat_dim, 128),
                nn.GELU(),
                nn.Dropout(cfg.head_dropout),
                nn.Linear(128, num_speakers),
            )
            if num_speakers > 0
            else None
        )

    def forward(
        self,
        imu_raw: torch.Tensor,
        sample_ids: torch.Tensor | None = None,
        view_ids: torch.Tensor | None = None,
        spec_aug_mask: torch.Tensor | None = None,
        anchor_ids: torch.Tensor | None = None,
    ) -> dict:
        spec = self.prepare_spec(
            imu_raw,
            sample_ids=sample_ids,
            view_ids=view_ids,
            spec_aug_mask=spec_aug_mask,
            anchor_ids=anchor_ids,
        )
        x = self.stem(spec)
        x1 = self.stage1(self.stage1_down(x))
        x2 = self.stage2(self.stage2_down(x1))
        x3 = self.stage3(self.stage3_down(x2))

        p1 = self.align_s1(x1)
        p2 = self.align_s2(x2)
        p3 = self.align_s3(x3)
        p1_to2 = self.proj_s1_to_s2(p1)
        p1h = self.proj_s1(p1)
        h2 = self.fuse_refine23(p2, p1_to2)
        h2h = self.proj_s2(h2)
        h3 = self.fuse_refine31(p3, h2h)
        xf = self.fuse2d(torch.cat([p1h, h2h, h3], dim=1))
        xf = self.fuse_block1(xf)
        xf = self.fuse_block2(xf)

        seq = self.bridge(xf)
        seq = self.temporal_block(seq)
        seq = self.temporal_global(seq)
        spec_feat = self.readout(self.pool(seq))
        spk_logits = (
            self.spk_head(self.spk_grl(spec_feat))
            if self.spk_head is not None
            else spec_feat.new_zeros(spec_feat.size(0), 0)
        )
        return {
            "spec_feat": spec_feat,
            "spec_cls": self.cls_head(spec_feat),
            "spec_rel_proj": F.normalize(self.rel_head(spec_feat), dim=-1),
            "spk_logits": spk_logits,
            "spec_seq": seq,
        }
