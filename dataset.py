from __future__ import annotations

"""emotion_next 的数据、去偏 teacher target 与结构化采样。"""

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, resample
from torch.utils.data import Dataset

from experiments.teacher_debias_projector.config import TeacherDebiasConfig
from experiments.teacher_debias_projector.model import TeacherDebiasProjector

from .config import CleanJointConfig as EmotionNextConfig
from .config import EMOTION2ID

TEACHER_UTT_LOGIT_REORDER = (0, 1, 3, 4, 2)


def _ensure_numpy_pickle_compat() -> None:
    try:
        import numpy._core  # type: ignore[attr-defined]  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    import numpy.core as np_core

    sys.modules.setdefault("numpy._core", np_core)
    for submodule in ("multiarray", "numeric", "umath", "_multiarray_umath"):
        try:
            module = __import__(f"numpy.core.{submodule}", fromlist=[submodule])
        except Exception:
            continue
        sys.modules.setdefault(f"numpy._core.{submodule}", module)


def resolve_path(path: str, cfg: EmotionNextConfig) -> Path:
    candidate = Path(str(path).replace("\\", "/"))
    if candidate.is_file():
        return candidate
    for base_dir in cfg.base_dirs:
        merged = cfg.project_root / base_dir / candidate
        if merged.is_file():
            return merged
    return cfg.project_root / candidate


def load_imu(path: Path, target_len: int) -> np.ndarray:
    mat = loadmat(path)
    axes = []
    for key in ("accel_x_g", "accel_y_g", "accel_z_g"):
        values = mat[key].flatten().astype(np.float32)
        if len(values) != target_len:
            values = resample(values, target_len).astype(np.float32)
        axes.append(values)
    return np.stack(axes, axis=0)


def highpass_filter(data: np.ndarray, cutoff: float, sample_rate: float, order: int) -> np.ndarray:
    if cutoff <= 0:
        return data
    nyquist = sample_rate / 2.0
    b, a = butter(order, cutoff / nyquist, btype="high")
    return filtfilt(b, a, data, axis=-1).astype(np.float32)


def teacher_cache_path(cfg: EmotionNextConfig, sample_index: int) -> Path:
    return resolve_path(os.path.join(cfg.teacher_cache_dir, f"{sample_index:05d}.npy"), cfg)


def load_teacher_final_emb(cfg: EmotionNextConfig, sample_index: int) -> np.ndarray:
    cache_path = teacher_cache_path(cfg, sample_index)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Teacher cache missing for sample {sample_index}: {cache_path}")
    _ensure_numpy_pickle_compat()
    cache = np.load(cache_path, allow_pickle=True).item()
    return np.asarray(cache["final_utt_emb"], dtype=np.float32)


def load_teacher_utt_logits(cfg: EmotionNextConfig, sample_index: int) -> np.ndarray:
    cache_path = teacher_cache_path(cfg, sample_index)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Teacher cache missing for sample {sample_index}: {cache_path}")
    _ensure_numpy_pickle_compat()
    cache = np.load(cache_path, allow_pickle=True).item()
    logits = np.asarray(cache["utt_logits"], dtype=np.float32).reshape(-1)
    if logits.shape[0] != len(TEACHER_UTT_LOGIT_REORDER):
        raise ValueError(f"Unexpected teacher utt_logits shape for sample {sample_index}: {logits.shape}")
    return logits[list(TEACHER_UTT_LOGIT_REORDER)]


def load_noise_bank(cfg: EmotionNextConfig) -> list[np.ndarray]:
    noise_bank: list[np.ndarray] = []
    noise_root = resolve_path(cfg.noise_dir, cfg)
    if not noise_root.is_dir():
        return noise_bank
    for subdir in ("jog", "node", "walk"):
        folder = noise_root / subdir
        if not folder.is_dir():
            continue
        for path in folder.glob("*.mat"):
            try:
                mat = loadmat(path)
                noise = np.stack(
                    [
                        mat["accel_x_g"].flatten(),
                        mat["accel_y_g"].flatten(),
                        mat["accel_z_g"].flatten(),
                    ],
                    axis=0,
                ).astype(np.float32)
                noise_bank.append(noise)
            except Exception:
                continue
    return noise_bank


def load_debiased_teacher_targets(cfg: EmotionNextConfig, sample_indices: list[int]) -> dict[int, np.ndarray]:
    """把原始 1024 维 teacher embedding 映射成 split_v2 的 256 维去偏 target。"""
    run_dir = resolve_path(cfg.teacher_debias_dir, cfg)
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best.pt"
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Debiased teacher run not found: {run_dir}")

    run_cfg = TeacherDebiasConfig(**json.loads(config_path.read_text(encoding="utf-8")))
    model = TeacherDebiasProjector(run_cfg)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    sample_indices = [int(i) for i in sample_indices]
    embs = np.stack([load_teacher_final_emb(cfg, idx) for idx in sample_indices]).astype(np.float32)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(sample_indices), 1024):
            batch = torch.from_numpy(embs[start : start + 1024])
            out = model(batch)
            outputs.append(out["z"].cpu().numpy().astype(np.float32))
    z = np.concatenate(outputs, axis=0)
    return {sample_idx: target for sample_idx, target in zip(sample_indices, z)}


def _aug_jitter(imu: np.ndarray, std: float, np_rng: np.random.Generator) -> np.ndarray:
    return imu + np_rng.normal(0.0, std, size=imu.shape).astype(np.float32)


def _aug_scale(imu: np.ndarray, scale_range: tuple[float, float], np_rng: np.random.Generator) -> np.ndarray:
    scale = float(np_rng.uniform(*scale_range))
    return (imu * scale).astype(np.float32)


def _aug_rotation(imu: np.ndarray, max_deg: float, np_rng: np.random.Generator) -> np.ndarray:
    angles = np.radians(np_rng.uniform(-max_deg, max_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = rot_z @ rot_y @ rot_x
    return (rot @ imu).astype(np.float32)


def _aug_magnitude_warp(imu: np.ndarray, sigma: float, np_rng: np.random.Generator, n_knots: int) -> np.ndarray:
    length = imu.shape[1]
    knot_values = np_rng.normal(1.0, sigma, n_knots).astype(np.float32)
    knot_x = np.linspace(0, length - 1, n_knots)
    full_x = np.arange(length)
    warp = np.interp(full_x, knot_x, knot_values).astype(np.float32)
    return (imu * warp[np.newaxis, :]).astype(np.float32)


def _aug_real_noise(
    imu: np.ndarray,
    noise_bank: list[np.ndarray],
    scale_range: tuple[float, float],
    py_rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    if not noise_bank:
        return imu
    noise = noise_bank[py_rng.randrange(len(noise_bank))]
    length = imu.shape[1]
    if noise.shape[1] < length:
        reps = (length // noise.shape[1]) + 1
        noise = np.tile(noise, (1, reps))
    start = py_rng.randint(0, noise.shape[1] - length)
    noise_seg = noise[:, start : start + length]
    scale = float(np_rng.uniform(*scale_range))
    return (imu + scale * noise_seg).astype(np.float32)


def sample_view_recipes(cfg: EmotionNextConfig) -> list[str | None]:
    """Return configured view recipes; string 'clean' maps to None."""
    configured = list(getattr(cfg, "view_recipes", ()) or [])
    if not configured:
        configured = ["clean", "jitter_scale", "rotation_small_scale", "weak_warp", "real_noise"]
    recipes: list[str | None] = []
    for recipe in configured:
        if recipe is None:
            recipes.append(None)
            continue
        name = str(recipe).strip().lower()
        recipes.append(None if name in {"", "clean", "none"} else name)
    return recipes


def apply_recipe(
    imu: np.ndarray,
    cfg: EmotionNextConfig,
    recipe_name: str | None,
    py_rng: random.Random,
    np_rng: np.random.Generator,
    noise_bank: list[np.ndarray],
) -> np.ndarray:
    work = imu.copy()
    if recipe_name is None:
        return work.astype(np.float32)
    if recipe_name == "jitter_scale":
        work = _aug_jitter(work, cfg.aug_jitter_std, np_rng)
        work = _aug_scale(work, cfg.aug_scale_range, np_rng)
    elif recipe_name == "rotation_small_scale":
        work = _aug_rotation(work, cfg.aug_rotation_max_deg, np_rng)
        work = _aug_scale(work, cfg.aug_small_scale_range, np_rng)
    elif recipe_name == "weak_warp":
        work = _aug_magnitude_warp(work, cfg.aug_warp_sigma, np_rng, cfg.aug_warp_knots)
    elif recipe_name == "real_noise":
        work = _aug_real_noise(work, noise_bank, cfg.aug_noise_scale, py_rng, np_rng)
    else:
        raise ValueError(f"Unknown recipe_name: {recipe_name}")
    return work.astype(np.float32)


def build_fixed_split(df: pd.DataFrame, cfg: EmotionNextConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    if "SampleIndex" not in df.columns:
        df["SampleIndex"] = np.arange(len(df))
    test_speakers = set(cfg.fixed_test_speakers)
    train_df = df[~df["Speaker_ID"].astype(str).isin(test_speakers)].reset_index(drop=True)
    eval_df = df[df["Speaker_ID"].astype(str).isin(test_speakers)].reset_index(drop=True)
    return train_df, eval_df


def compute_class_weights(df: pd.DataFrame) -> torch.Tensor:
    counts = np.ones(len(EMOTION2ID), dtype=np.float32)
    for label in df["Emotion"].map(EMOTION2ID):
        counts[int(label)] += 1.0
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


class EmotionAnchorDataset(Dataset):
    """anchor 级样本；view 在 collate 阶段展开。"""

    def __init__(
        self,
        df: pd.DataFrame,
        cfg: EmotionNextConfig,
        mode: str,
        noise_bank: list[np.ndarray] | None = None,
        include_teacher: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.mode = mode
        self.include_teacher = include_teacher
        self.noise_bank = noise_bank or []
        self.current_epoch = 0
        self.preload_imu_in_memory = bool(getattr(cfg, "preload_imu_in_memory", False))

        full_df = pd.read_csv(resolve_path(cfg.csv_path, cfg))
        all_speakers = sorted(full_df["Speaker_ID"].astype(str).unique())
        all_texts = sorted(full_df["Text_ID"].astype(str).unique())
        self.speaker2id = {speaker: idx for idx, speaker in enumerate(all_speakers)}
        self.text2id = {text: idx for idx, text in enumerate(all_texts)}

        self.labels = [EMOTION2ID[row["Emotion"]] for _, row in self.df.iterrows()]
        self.speaker_ids = [self.speaker2id[str(row["Speaker_ID"])] for _, row in self.df.iterrows()]
        self.text_ids = [self.text2id[str(row["Text_ID"])] for _, row in self.df.iterrows()]
        self.is_neutral_flags = [bool(row["Is_Neutral_Text"]) for _, row in self.df.iterrows()]
        self.use_neutral_ref = bool(getattr(cfg, "b_neutral_ref_enabled", False))
        self.neutral_ref_rows: dict[int, pd.Series] = {}
        if self.use_neutral_ref:
            neutral_rows: dict[tuple[str, str], pd.Series] = {}
            for _, ref_row in self.df.iterrows():
                if str(ref_row["Emotion"]) != "neutral" or not bool(ref_row["Is_Neutral_Text"]):
                    continue
                key = (str(ref_row["Speaker_ID"]), str(ref_row["Text_ID"]))
                neutral_rows[key] = ref_row
            for _, row in self.df.iterrows():
                if not bool(row["Is_Neutral_Text"]) or str(row["Emotion"]) == "neutral":
                    continue
                key = (str(row["Speaker_ID"]), str(row["Text_ID"]))
                ref_row = neutral_rows.get(key)
                if ref_row is not None:
                    self.neutral_ref_rows[int(row["SampleIndex"])] = ref_row

        self.teacher_target_lookup: dict[int, np.ndarray] = {}
        self.teacher_final_lookup: dict[int, np.ndarray] = {}
        self.teacher_utt_logits_lookup: dict[int, np.ndarray] = {}
        if include_teacher:
            sample_indices = self.df["SampleIndex"].astype(int).tolist()
            self.teacher_target_lookup = load_debiased_teacher_targets(cfg, sample_indices)
            self.teacher_final_lookup = {
                int(sample_idx): load_teacher_final_emb(cfg, int(sample_idx))
                for sample_idx in sample_indices
            }
            if float(getattr(cfg, "b_only_w_kd", 0.0)) > 0.0:
                self.teacher_utt_logits_lookup = {
                    int(sample_idx): load_teacher_utt_logits(cfg, int(sample_idx))
                    for sample_idx in sample_indices
                }

        self.imu_lookup: dict[int, np.ndarray] = {}
        if self.preload_imu_in_memory:
            for _, row in self.df.iterrows():
                sample_index = int(row["SampleIndex"])
                if sample_index in self.imu_lookup:
                    continue
                imu_path = resolve_path(row["Path_IMU"], self.cfg)
                imu = load_imu(imu_path, self.cfg.segment_len)
                imu = highpass_filter(imu, self.cfg.highpass_cutoff, self.cfg.sample_rate, self.cfg.highpass_order)
                self.imu_lookup[sample_index] = imu.astype(np.float32, copy=False)

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def _load_imu_for_row(self, row: pd.Series) -> np.ndarray:
        sample_index = int(row["SampleIndex"])
        if sample_index in self.imu_lookup:
            return self.imu_lookup[sample_index]
        imu_path = resolve_path(row["Path_IMU"], self.cfg)
        imu = load_imu(imu_path, self.cfg.segment_len)
        return highpass_filter(imu, self.cfg.highpass_cutoff, self.cfg.sample_rate, self.cfg.highpass_order)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        sample_index = int(row["SampleIndex"])
        imu = self._load_imu_for_row(row)
        item = {
            "sample_index": sample_index,
            "imu": imu.astype(np.float32),
            "label": EMOTION2ID[row["Emotion"]],
            "speaker_id": self.speaker2id[str(row["Speaker_ID"])],
            "text_id": self.text2id[str(row["Text_ID"])],
            "is_neutral_text": bool(row["Is_Neutral_Text"]),
        }
        ref_row = self.neutral_ref_rows.get(sample_index)
        if ref_row is not None:
            item["neutral_ref_sample_index"] = int(ref_row["SampleIndex"])
            item["neutral_ref_imu"] = self._load_imu_for_row(ref_row).astype(np.float32)
        if self.include_teacher:
            item["teacher_target_256"] = self.teacher_target_lookup[sample_index]
            item["teacher_target_1024"] = self.teacher_final_lookup[sample_index]
            if float(getattr(self.cfg, "b_only_w_kd", 0.0)) > 0.0:
                item["teacher_utt_logits"] = self.teacher_utt_logits_lookup[sample_index]
        return item

    def get_sample_to_imu(self) -> dict[int, np.ndarray]:
        if self.imu_lookup:
            return self.imu_lookup

        sample_to_imu: dict[int, np.ndarray] = {}
        for _, row in self.df.iterrows():
            sample_index = int(row["SampleIndex"])
            if sample_index in sample_to_imu:
                continue
            imu_path = resolve_path(row["Path_IMU"], self.cfg)
            imu = load_imu(imu_path, self.cfg.segment_len)
            imu = highpass_filter(imu, self.cfg.highpass_cutoff, self.cfg.sample_rate, self.cfg.highpass_order)
            sample_to_imu[sample_index] = imu.astype(np.float32, copy=False)
        return sample_to_imu


class StructuredBatchSampler:
    """48 anchors = 24 semantic + 24 identity。"""

    def __init__(self, dataset: EmotionAnchorDataset, batch_size: int, semantic_quota: int, seed: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.semantic_quota = min(max(int(semantic_quota), 0), batch_size)
        self.identity_quota = batch_size - self.semantic_quota
        self.seed = seed
        self._epoch = 0
        self._n_samples = len(dataset)

        self.by_text_emotion = defaultdict(lambda: defaultdict(list))
        self.by_emotion_speaker_non_neutral = defaultdict(lambda: defaultdict(list))
        self.speaker_to_emotions_non_neutral = defaultdict(set)

        for idx, (label, speaker_id, text_id, is_neutral) in enumerate(
            zip(dataset.labels, dataset.speaker_ids, dataset.text_ids, dataset.is_neutral_flags)
        ):
            if is_neutral:
                self.by_text_emotion[text_id][label].append(idx)
            else:
                self.by_emotion_speaker_non_neutral[label][speaker_id].append(idx)
                self.speaker_to_emotions_non_neutral[speaker_id].add(label)

        self.semantic_pair_keys = self._collect_semantic_pair_keys()
        self.identity_pair_keys = self._collect_identity_pair_keys()

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self._n_samples // self.batch_size

    def _collect_semantic_pair_keys(self) -> list[tuple[int, int]]:
        texts = sorted(self.by_text_emotion.keys())
        pair_keys = set()
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                shared = sorted(set(self.by_text_emotion[texts[i]].keys()) & set(self.by_text_emotion[texts[j]].keys()))
                if len(shared) < 2:
                    continue
                for a in range(len(shared)):
                    for b in range(a + 1, len(shared)):
                        pair_keys.add((shared[a], shared[b]))
        return sorted(pair_keys)

    def _collect_identity_pair_keys(self) -> list[tuple[int, int]]:
        speakers = sorted(self.speaker_to_emotions_non_neutral.keys())
        pair_keys = set()
        for i in range(len(speakers)):
            for j in range(i + 1, len(speakers)):
                shared = sorted(self.speaker_to_emotions_non_neutral[speakers[i]] & self.speaker_to_emotions_non_neutral[speakers[j]])
                if len(shared) < 2:
                    continue
                for a in range(len(shared)):
                    for b in range(a + 1, len(shared)):
                        pair_keys.add((shared[a], shared[b]))
        return sorted(pair_keys)

    def _try_semantic_motif(self, rng: random.Random, used: set[int], pair_key: tuple[int, int] | None) -> list[int] | None:
        texts = list(self.by_text_emotion.keys())
        rng.shuffle(texts)
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                t1, t2 = texts[i], texts[j]
                shared = sorted(set(self.by_text_emotion[t1].keys()) & set(self.by_text_emotion[t2].keys()))
                if len(shared) < 2:
                    continue
                if pair_key is not None:
                    if pair_key[0] not in shared or pair_key[1] not in shared:
                        continue
                    e1, e2 = pair_key
                else:
                    rng.shuffle(shared)
                    e1, e2 = shared[:2]
                keys = [(t1, e1), (t2, e1), (t1, e2), (t2, e2)]
                rows = []
                for text_id, emotion in keys:
                    candidates = [idx for idx in self.by_text_emotion[text_id][emotion] if idx not in used]
                    if not candidates:
                        rows = []
                        break
                    rows.append(rng.choice(candidates))
                if len(rows) == 4:
                    return rows
        return None

    def _try_identity_motif(self, rng: random.Random, used: set[int], pair_key: tuple[int, int] | None) -> list[int] | None:
        speakers = list(self.speaker_to_emotions_non_neutral.keys())
        rng.shuffle(speakers)
        for i in range(len(speakers)):
            for j in range(i + 1, len(speakers)):
                s1, s2 = speakers[i], speakers[j]
                shared = sorted(self.speaker_to_emotions_non_neutral[s1] & self.speaker_to_emotions_non_neutral[s2])
                if len(shared) < 2:
                    continue
                if pair_key is not None:
                    if pair_key[0] not in shared or pair_key[1] not in shared:
                        continue
                    e1, e2 = pair_key
                else:
                    rng.shuffle(shared)
                    e1, e2 = shared[:2]
                keys = [(e1, s1), (e1, s2), (e2, s1), (e2, s2)]
                rows = []
                for emotion, speaker in keys:
                    candidates = [idx for idx in self.by_emotion_speaker_non_neutral[emotion][speaker] if idx not in used]
                    if not candidates:
                        rows = []
                        break
                    rows.append(rng.choice(candidates))
                if len(rows) == 4:
                    return rows
        return None

    def __iter__(self):
        rng = random.Random(self.seed + 7919 * self._epoch)
        for _ in range(len(self)):
            batch: list[int] = []
            used: set[int] = set()

            semantic_quota = self.semantic_quota - (self.semantic_quota % 4)
            identity_quota = self.identity_quota - (self.identity_quota % 4)

            pair_keys = list(self.semantic_pair_keys)
            rng.shuffle(pair_keys)
            pair_cursor = 0
            while len(batch) + 4 <= semantic_quota:
                pair_key = pair_keys[pair_cursor % len(pair_keys)] if pair_keys else None
                pair_cursor += 1
                motif = self._try_semantic_motif(rng, used, pair_key)
                if motif is None and pair_key is not None:
                    motif = self._try_semantic_motif(rng, used, None)
                if motif is None:
                    break
                batch.extend(motif)
                used.update(motif)

            pair_keys = list(self.identity_pair_keys)
            rng.shuffle(pair_keys)
            pair_cursor = 0
            while len(batch) + 4 <= semantic_quota + identity_quota:
                pair_key = pair_keys[pair_cursor % len(pair_keys)] if pair_keys else None
                pair_cursor += 1
                motif = self._try_identity_motif(rng, used, pair_key)
                if motif is None and pair_key is not None:
                    motif = self._try_identity_motif(rng, used, None)
                if motif is None:
                    break
                batch.extend(motif)
                used.update(motif)

            if len(batch) < self.batch_size:
                leftovers = list(range(self._n_samples))
                rng.shuffle(leftovers)
                for idx in leftovers:
                    if idx in used:
                        continue
                    batch.append(idx)
                    used.add(idx)
                    if len(batch) >= self.batch_size:
                        break

            rng.shuffle(batch)
            yield batch[: self.batch_size]


def make_train_collate_fn(dataset: EmotionAnchorDataset, cfg: EmotionNextConfig) -> Callable:
    recipes = sample_view_recipes(cfg)

    def collate(batch: list[dict]) -> dict:
        imu_views = []
        labels = []
        speaker_ids = []
        text_ids = []
        is_neutral = []
        anchor_ids = []
        view_ids = []
        is_canonical = []
        teacher_targets_256 = []
        teacher_targets_1024 = []
        include_teacher = "teacher_target_256" in batch[0]

        for item in batch:
            sample_index = int(item["sample_index"])
            for view_id, recipe_name in enumerate(recipes):
                seed = cfg.seed + dataset.current_epoch * 100003 + sample_index * 97 + view_id * 1009
                py_rng = random.Random(seed)
                np_rng = np.random.default_rng(seed)
                imu_view = apply_recipe(item["imu"], cfg, recipe_name, py_rng, np_rng, dataset.noise_bank)
                imu_views.append(torch.tensor(imu_view, dtype=torch.float32))
                labels.append(item["label"])
                speaker_ids.append(item["speaker_id"])
                text_ids.append(item["text_id"])
                is_neutral.append(item["is_neutral_text"])
                anchor_ids.append(sample_index)
                view_ids.append(view_id)
                is_canonical.append(view_id == 0)
                if include_teacher:
                    teacher_targets_256.append(item["teacher_target_256"])
                    teacher_targets_1024.append(item["teacher_target_1024"])

        out = {
            "imu_raw": torch.stack(imu_views),
            "label": torch.tensor(labels, dtype=torch.long),
            "speaker_id": torch.tensor(speaker_ids, dtype=torch.long),
            "text_id": torch.tensor(text_ids, dtype=torch.long),
            "is_neutral_text": torch.tensor(is_neutral, dtype=torch.bool),
            "anchor_id": torch.tensor(anchor_ids, dtype=torch.long),
            "view_id": torch.tensor(view_ids, dtype=torch.long),
            "is_canonical": torch.tensor(is_canonical, dtype=torch.bool),
        }
        if include_teacher:
            out["teacher_target_256"] = torch.tensor(np.stack(teacher_targets_256), dtype=torch.float32)
            out["teacher_target_1024"] = torch.tensor(np.stack(teacher_targets_1024), dtype=torch.float32)
        return out

    return collate


def collate_eval_fn(batch: list[dict]) -> dict:
    out = {
        "imu_raw": torch.stack([torch.tensor(item["imu"], dtype=torch.float32) for item in batch]),
        "label": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        "speaker_id": torch.tensor([item["speaker_id"] for item in batch], dtype=torch.long),
        "text_id": torch.tensor([item["text_id"] for item in batch], dtype=torch.long),
        "is_neutral_text": torch.tensor([item["is_neutral_text"] for item in batch], dtype=torch.bool),
        "anchor_id": torch.tensor([item["sample_index"] for item in batch], dtype=torch.long),
        "view_id": torch.zeros(len(batch), dtype=torch.long),
        "is_canonical": torch.ones(len(batch), dtype=torch.bool),
    }
    if "teacher_target_256" in batch[0]:
        out["teacher_target_256"] = torch.tensor(np.stack([item["teacher_target_256"] for item in batch]), dtype=torch.float32)
        out["teacher_target_1024"] = torch.tensor(np.stack([item["teacher_target_1024"] for item in batch]), dtype=torch.float32)
    return out
