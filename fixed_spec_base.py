from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .config import CleanJointConfig


class FixedSpecBase(nn.Module):
    def __init__(self, cfg: CleanJointConfig, *, enable_spec_aug: bool):
        super().__init__()
        self.cfg = cfg
        self.enable_spec_aug = bool(enable_spec_aug)
        self._spec_cache: dict[int, torch.Tensor] = {}
        self.register_buffer("stft_window", torch.hann_window(int(cfg.stft_win)), persistent=False)

    def compute_stft(self, imu_raw: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x = imu_raw.float()
            x = x - x.mean(dim=-1, keepdim=True)
            batch_size, channels, steps = x.shape
            stft = torch.stft(
                x.reshape(batch_size * channels, steps),
                n_fft=int(self.cfg.stft_n_fft),
                hop_length=int(self.cfg.stft_hop),
                win_length=int(self.cfg.stft_win),
                window=self.stft_window.to(x.device),
                return_complex=True,
            ).abs()
            stft = torch.log1p(stft)
            spec = stft.view(batch_size, channels, stft.size(-2), stft.size(-1))
            mean = spec.mean(dim=(1, 2, 3), keepdim=True)
            std = spec.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
            return (spec - mean) / std

    def _get_cached_spec(self, imu_raw: torch.Tensor, sample_ids: torch.Tensor | None) -> torch.Tensor:
        if sample_ids is None:
            return self.compute_stft(imu_raw)

        ids = [int(x) for x in sample_ids.detach().cpu().tolist()]
        specs: list[torch.Tensor | None] = [None] * len(ids)
        miss_pos: list[int] = []
        miss_ids: list[int] = []
        for pos, sample_id in enumerate(ids):
            cached = self._spec_cache.get(sample_id)
            if cached is None:
                miss_pos.append(pos)
                miss_ids.append(sample_id)
            else:
                specs[pos] = cached

        if miss_pos:
            miss_index = torch.tensor(miss_pos, device=imu_raw.device, dtype=torch.long)
            miss_spec = self.compute_stft(imu_raw.index_select(0, miss_index)).detach().cpu().to(torch.float16)
            for pos, sample_id, spec in zip(miss_pos, miss_ids, miss_spec):
                cached_spec = spec.contiguous()
                self._spec_cache[sample_id] = cached_spec
                specs[pos] = cached_spec

        stacked = torch.stack([spec for spec in specs if spec is not None], dim=0)
        return stacked.to(device=imu_raw.device, dtype=torch.float32, non_blocking=True)

    @torch.no_grad()
    def preload_spec_cache(self, sample_to_imu: dict[int, np.ndarray], device: str, batch_size: int = 256) -> int:
        pending = [
            (int(sample_id), imu)
            for sample_id, imu in sample_to_imu.items()
            if int(sample_id) not in self._spec_cache
        ]
        if not pending:
            return 0

        was_training = self.training
        self.eval()
        for start in range(0, len(pending), max(int(batch_size), 1)):
            chunk = pending[start:start + max(int(batch_size), 1)]
            ids = [sample_id for sample_id, _ in chunk]
            imu_np = np.stack([imu for _, imu in chunk], axis=0).astype(np.float32, copy=False)
            imu_tensor = torch.from_numpy(imu_np).to(device=device, non_blocking=True)
            id_tensor = torch.tensor(ids, device=device, dtype=torch.long)
            _ = self._get_cached_spec(imu_tensor, id_tensor)
        if was_training:
            self.train()
        return len(pending)

    def _active_spec_aug_mask(self, batch_size: int, view_ids: torch.Tensor | None, device: torch.device) -> torch.Tensor:
        if not bool(getattr(self.cfg, "spec_aug_nonclean_only", False)):
            return torch.ones(batch_size, device=device, dtype=torch.bool)
        if view_ids is None:
            return torch.ones(batch_size, device=device, dtype=torch.bool)

        targets = tuple(int(v) for v in getattr(self.cfg, "spec_aug_view_ids", ()))
        if not targets:
            return (view_ids != 0).detach().to(device=device)

        active = torch.zeros(batch_size, device=device, dtype=torch.bool)
        for target in targets:
            active |= view_ids == target
        return active.detach()

    def _make_one_spec_aug_mask(self, freq_bins: int, steps: int, device: torch.device) -> torch.Tensor:
        one = torch.zeros(1, 1, freq_bins, steps, device=device, dtype=torch.bool)
        time_width = min(int(self.cfg.spec_time_mask_width), max(steps - 1, 1))
        freq_width = min(int(self.cfg.spec_freq_mask_width), max(freq_bins - 1, 1))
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
        return one

    def _spec_augment(
        self,
        spec: torch.Tensor,
        view_ids: torch.Tensor | None,
        anchor_ids: torch.Tensor | None,
        spec_aug_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.training or not self.enable_spec_aug:
            return spec
        out = spec.clone()
        if spec_aug_mask is not None:
            mask = spec_aug_mask.to(device=out.device, dtype=torch.bool)
            return out.masked_fill(mask.expand_as(out), 0.0)

        batch_size, _, freq_bins, steps = out.shape
        active = self._active_spec_aug_mask(batch_size, view_ids, out.device)
        if not bool(active.any().item()):
            return out

        if bool(getattr(self.cfg, "shared_spec_aug_masks", False)) and anchor_ids is not None:
            anchors = anchor_ids.detach().to(device=out.device)
            mask = torch.zeros(batch_size, 1, freq_bins, steps, device=out.device, dtype=torch.bool)
            for anchor in torch.unique(anchors):
                member = (anchors == anchor) & active
                if bool(member.any().item()):
                    one = self._make_one_spec_aug_mask(freq_bins, steps, out.device)
                    mask[member] = one.expand(int(member.sum().item()), -1, -1, -1)
            return out.masked_fill(mask.expand_as(out), 0.0)

        mask = torch.zeros(batch_size, 1, freq_bins, steps, device=out.device, dtype=torch.bool)
        for batch_idx in range(batch_size):
            if bool(active[batch_idx].item()):
                mask[batch_idx] = self._make_one_spec_aug_mask(freq_bins, steps, out.device)
        return out.masked_fill(mask.expand_as(out), 0.0)

    def prepare_spec(
        self,
        imu_raw: torch.Tensor,
        sample_ids: torch.Tensor | None,
        view_ids: torch.Tensor | None,
        spec_aug_mask: torch.Tensor | None,
        anchor_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        spec = self._get_cached_spec(imu_raw, sample_ids)
        return self._spec_augment(spec, view_ids=view_ids, anchor_ids=anchor_ids, spec_aug_mask=spec_aug_mask)
