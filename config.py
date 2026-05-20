from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


EMOTION2ID = {"fearful": 0, "happy": 1, "sad": 2, "surprised": 3, "neutral": 4}
ID2EMOTION = {v: k for k, v in EMOTION2ID.items()}


@dataclass
class CleanJointConfig:
    """Minimal user-facing config for the fixed clean joint experiment."""

    # data
    csv_path: str = "autodl-tmp/step1_prepared/full_strict_1to1_audiofeat.csv"
    base_dirs: tuple[str, ...] = ("autodl-tmp/step1_prepared", ".")
    noise_dir: str = "autodl-tmp/mydata_IMU_noise"
    teacher_cache_dir: str = "autodl-tmp/audio_teacher_v1_clean"
    teacher_debias_dir: str = "checkpoints/teacher_debias_projector/teacher_debias_split_v2"
    save_dir: str = "checkpoints/emotion_joint_clean"
    experiment_name: str = "clean_joint_mainline_fpn1_fixed_v1"

    # split / loader
    anchor_batch_size: int = 40
    semantic_anchor_quota: int = 20
    num_views: int = 5
    num_workers: int = 24
    eval_batch_size: int = 20
    fixed_test_speakers: tuple[str, ...] = (
        "luyuxin",
        "wushuang",
        "hujunyang",
        "zhouyizhou",
        "lvdingchang",
        "wangxingwei",
    )

    # signal / augmentation
    sample_rate: float = 500.0
    segment_len: int = 2500
    highpass_cutoff: float = 5.0
    highpass_order: int = 4
    stft_n_fft: int = 128
    stft_win: int = 64
    stft_hop: int = 16
    view_recipes: tuple[str, ...] = ("clean", "jitter_scale", "rotation_small_scale", "weak_warp", "real_noise")
    aug_jitter_std: float = 0.02
    aug_scale_range: tuple[float, float] = (0.85, 1.15)
    aug_small_scale_range: tuple[float, float] = (0.88, 1.12)
    aug_rotation_max_deg: float = 18.0
    aug_warp_sigma: float = 0.16
    aug_warp_knots: int = 5
    aug_noise_scale: tuple[float, float] = (0.10, 0.30)

    # STFT cache / SpecAugment
    preload_a_spec_cache: bool = True
    preload_b_spec_cache: bool = True
    spec_cache_batch_size: int = 256
    a_enable_spec_aug: bool = False
    b_enable_spec_aug: bool = False
    shared_spec_aug_masks: bool = False
    spec_aug_nonclean_only: bool = True
    spec_aug_view_ids: tuple[int, ...] = ()
    spec_time_mask_width: int = 12
    spec_time_mask_count: int = 3
    spec_time_mask_prob: float = 0.6
    spec_freq_mask_width: int = 6
    spec_freq_mask_count: int = 3
    spec_freq_mask_prob: float = 0.6

    # fixed dimensions
    num_classes: int = 5
    num_speakers: int = 0
    feat_dim: int = 256
    proj_dim: int = 256
    distill_target_dim: int = 1024

    # fixed model regularization
    dropout: float = 0.30
    drop_path: float = 0.20
    head_dropout: float = 0.45
    input_dropout: float = 0.10
    grl_lambda: float = 1.0
    spk_warmup_start: int = 5
    spk_warmup_end: int = 15

    # B branch. Default keeps the old FPN1 spec route; raw_stageconf is the raw IMU route.
    b_encoder_type: str = "fpn1"  # fpn1 | raw_stageconf
    rt_stem_dropout: float = 0.15
    rt_head_dropout: float = 0.30
    rt_dropout: float = 0.30
    rt_drop_path: float = 0.20
    rt_dim: int = 256
    rt_teacher_dim: int = 1024
    rt_ostsa_stageconf_frontend_type: str = "physics_multirate"
    rt_ostsa_stageconf_stage_dims: tuple[int, int, int, int] = (96, 128, 160, 192)
    rt_ostsa_stageconf_stage_blocks: tuple[int, int, int, int] = (1, 1, 1, 1)
    rt_ostsa_stageconf_stage1_type: str = "osts"
    rt_ostsa_stageconf_stage2_type: str = "conformer"
    rt_ostsa_stageconf_stage3_type: str = "conformer"
    rt_ostsa_stageconf_stage4_type: str = "conformer"
    rt_ostsa_stageconf_tail_type: str = "conformer"
    rt_ostsa_stageconf_segment_count: int = 5
    rt_ostsa_stageconf_mfa_type: str = "baseline"
    rt_ostsa_stageconf_mfa_heads: int = 4
    rt_ostsa_stageconf_fusion_dim: int = 192
    rt_ostsa_stageconf_dropout: float = 0.30
    rt_ostsa_stageconf_heads: int = 4
    rt_ostsa_stageconf_ffn_mult: float = 2.0
    rt_ostsa_stageconf_conv_kernel: int = 31
    rt_ostsa_stageconf_tail_layers: int = 1
    rt_ostsa_stageconf_downsample_type: str = "anti_alias"
    rt_ostsa_stageconf_readout_type: str = "asp"
    rt_ostsa_stageconf_highlow_split_type: str = "avg"
    rt_ostsa_stageconf_highlow_cutoff_hz: float = 8.0
    rt_ostsa_stageconf_highlow_filter_taps: int = 129
    rt_ostsa_stageconf_triband_low_cutoff_hz: float = 10.0
    rt_ostsa_stageconf_triband_mid_cutoff_hz: float = 50.0
    rt_ostsa_stageconf_triband_filter_taps: int = 257
    rt_ostsa_stageconf_triband_stem_lane_ch: int = 32
    rt_ostsa_stageconf_input_smooth_kernel: int = 1
    rt_ostsa_stageconf_input_smooth_mode: str = "linear"
    rt_ostsa_stageconf_input_smooth_output: str = "smooth"
    rt_ostsa_stageconf_hilbert_low_hz: float = 80.0
    rt_ostsa_stageconf_hilbert_high_hz: float = 245.0
    rt_ostsa_stageconf_hilbert_smooth: int = 5
    rt_ostsa_stageconf_hilbert_ch: int = 16
    rt_spk_head_hidden: int = 256

    # losses: A is mainline distill route, B is fpn1 cls+GRL route, fuse is final classifier.
    a_w_distill_cos: float = 1.0
    a_w_view: float = 0.05
    a_w_cls: float = 0.0
    b_w_cls: float = 0.10
    b_w_spk: float = 0.05
    fusion_w_cls: float = 1.0
    fusion_w_supcon: float = 0.0
    fusion_w_sem: float = 0.0
    supcon_temp: float = 0.10
    sem_margin: float = 0.50
    supcon_warmup_start: int = 5
    supcon_warmup_end: int = 10
    sem_warmup_start: int = 8
    sem_warmup_end: int = 18
    label_smoothing: float = 0.05

    # fusion training controls
    detach_fuse_a: bool = False
    detach_fuse_b: bool = False
    branch_keep_both: float = 1.0
    branch_drop_a: float = 0.0
    branch_drop_b: float = 0.0
    fusion_type: str = "seq_bquerya"  # seq_bquerya | seq_aqueryb | seq_bicross_direct | seq_pattern | seq_concat_conv | feat_gate | feat_gate_aproj | feat_gate_abproj | logit_gate_aprobe
    fusion_seq_len: int = 78
    fusion_a_seq_len: int = 0
    fusion_b_seq_len: int = 0
    fusion_pattern_tokens: int = 32
    fusion_concat_blocks: int = 1
    fusion_concat_hidden_dim: int = 256
    fusion_gate_bias: float = -2.0
    fusion_local_kind: str = "light"  # none | light | osts
    fusion_local_res_scale_init: float = 1e-3

    # optional A-branch initialization
    a_init_run: str = ""
    a_init_ckpt: str = "best_probe.pt"
    freeze_a: bool = False
    b_init_run: str = ""
    b_init_ckpt: str = "best_probe.pt"

    # optimization
    lr: float = 4e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-3
    warmup_epochs: int = 3
    hold_epochs: int = 5
    max_epochs: int = 50
    patience: int = 30
    grad_clip: float = 1.0
    use_ema: bool = False
    ema_decay: float = 0.995

    # probe validation
    probe_batch_size: int = 128
    probe_train_epochs: int = 30
    probe_patience: int = 20
    probe_lr: float = 1e-3
    probe_fit_max_samples: int = 0
    enable_probe: bool = True
    probe_primary_metric: bool = True

    # runtime
    preload_imu_in_memory: bool = True
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    @property
    def run_dir(self) -> Path:
        return self.project_root / self.save_dir / self.experiment_name

    def to_dict(self) -> dict:
        return asdict(self)


CFG = CleanJointConfig()


def save_config(cfg: CleanJointConfig) -> None:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2, ensure_ascii=False)
