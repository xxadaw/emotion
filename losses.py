from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CleanJointConfig


def warmup_factor(epoch: int | None, start: int, end: int) -> float:
    if epoch is None:
        return 1.0
    if epoch < start:
        return 0.0
    if epoch >= end:
        return 1.0
    span = max(end - start, 1)
    return float(epoch - start + 1) / float(span)


class CleanJointLoss(nn.Module):
    def __init__(self, cfg: CleanJointConfig):
        super().__init__()
        self.cfg = cfg

    def _weighted_ce(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        counts = torch.bincount(labels, minlength=self.cfg.num_classes).float() + 1.0
        weights = counts.sum() / (self.cfg.num_classes * counts)
        return F.cross_entropy(
            logits,
            labels,
            weight=weights.to(logits.device),
            label_smoothing=float(self.cfg.label_smoothing),
        )

    @staticmethod
    def _cosine_distill(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return (1.0 - (F.normalize(student, dim=-1) * F.normalize(teacher, dim=-1)).sum(dim=-1)).mean()

    @staticmethod
    def _logmag(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        s_mag = torch.norm(student, p=2, dim=-1)
        t_mag = torch.norm(teacher, p=2, dim=-1)
        return F.mse_loss(torch.log(s_mag + 1e-6), torch.log(t_mag + 1e-6))

    @staticmethod
    def _view(feat: torch.Tensor, anchor_id: torch.Tensor, view_id: torch.Tensor) -> torch.Tensor:
        anchor_list = anchor_id.detach().cpu().tolist()
        view_list = view_id.detach().cpu().tolist()
        clean_index = {
            int(anchor): idx
            for idx, (anchor, view) in enumerate(zip(anchor_list, view_list))
            if int(view) == 0
        }
        if not clean_index:
            return feat.new_tensor(0.0)
        paired_index = torch.tensor(
            [clean_index[int(anchor)] for anchor in anchor_list],
            device=feat.device,
            dtype=torch.long,
        )
        clean_target = feat.index_select(0, paired_index).detach()
        aug_mask = view_id != 0
        if aug_mask.sum().item() == 0:
            return feat.new_tensor(0.0)
        return (
            1.0
            - (
                F.normalize(feat[aug_mask], dim=-1)
                * F.normalize(clean_target[aug_mask], dim=-1)
            ).sum(dim=-1)
        ).mean()

    @staticmethod
    def _speaker(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.new_tensor(0.0)
        return F.cross_entropy(logits, labels)

    def _id_supcon(self, feat: torch.Tensor, batch: dict) -> torch.Tensor:
        if feat.size(0) < 4:
            return feat.new_tensor(0.0)
        z = F.normalize(feat, dim=-1)
        labels = batch["label"]
        speakers = batch["speaker_id"]
        anchors = batch["anchor_id"]
        sim = torch.matmul(z, z.t()) / float(self.cfg.supcon_temp)
        n = sim.size(0)
        eye = torch.eye(n, device=sim.device, dtype=torch.bool)
        same_anchor = anchors.unsqueeze(0) == anchors.unsqueeze(1)
        valid_pair = ~(eye | same_anchor)
        positive_mask = (
            (labels.unsqueeze(0) == labels.unsqueeze(1))
            & (speakers.unsqueeze(0) != speakers.unsqueeze(1))
            & valid_pair
        )
        negative_mask = (
            (labels.unsqueeze(0) != labels.unsqueeze(1))
            & (speakers.unsqueeze(0) == speakers.unsqueeze(1))
            & valid_pair
        )
        logits_mask = positive_mask | negative_mask
        if positive_mask.sum().item() == 0 or negative_mask.sum().item() == 0:
            return feat.new_tensor(0.0)
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * logits_mask.float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        pos_count = positive_mask.sum(dim=1)
        neg_count = negative_mask.sum(dim=1)
        valid = (pos_count > 0) & (neg_count > 0)
        if valid.sum().item() == 0:
            return feat.new_tensor(0.0)
        loss = -(positive_mask.float() * log_prob).sum(dim=1) / pos_count.clamp(min=1)
        return loss[valid].mean()

    def _sem_triplet(self, feat: torch.Tensor, batch: dict) -> torch.Tensor:
        canonical = batch.get("is_canonical", torch.ones_like(batch["label"], dtype=torch.bool))
        mask = batch["is_neutral_text"] & canonical
        if mask.sum().item() < 4:
            return feat.new_tensor(0.0)
        z = F.normalize(feat[mask], dim=-1)
        labels = batch["label"][mask]
        texts = batch["text_id"][mask]
        anchors = batch["anchor_id"][mask]
        losses = []
        for idx in range(z.size(0)):
            pos_idx = torch.where(
                (labels == labels[idx]) & (texts != texts[idx]) & (anchors != anchors[idx])
            )[0]
            neg_idx = torch.where(
                (texts == texts[idx]) & (labels != labels[idx]) & (anchors != anchors[idx])
            )[0]
            if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                continue
            pos_pick = pos_idx[random.randrange(pos_idx.numel())]
            neg_pick = neg_idx[random.randrange(neg_idx.numel())]
            d_ap = 1.0 - (z[idx] * z[pos_pick]).sum()
            d_an = 1.0 - (z[idx] * z[neg_pick]).sum()
            losses.append(torch.relu(d_ap - d_an + float(self.cfg.sem_margin)))
        if not losses:
            return feat.new_tensor(0.0)
        return torch.stack(losses).mean()

    def _distill(self, emb: torch.Tensor, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        key = "teacher_target_1024" if int(self.cfg.distill_target_dim) == 1024 else "teacher_target_256"
        if key not in batch:
            zero = emb.new_tensor(0.0)
            return zero, zero
        target = batch[key]
        return self._cosine_distill(emb, target), self._logmag(emb, target)

    def _branch_metrics(self, out: dict, batch: dict) -> dict[str, torch.Tensor]:
        dcos, dmag = self._distill(out["spec_distill_emb"], batch)
        return {
            "cls": self._weighted_ce(out["spec_aux_logits"], batch["label"]),
            "view": self._view(out.get("view_feat", out["spec_feat"]), batch["anchor_id"], batch["view_id"]),
            "dcos": dcos,
            "dmag": dmag,
            "spk": self._speaker(out["spk_logits"], batch["speaker_id"]),
        }

    def forward(
        self,
        model_out: dict,
        batch: dict,
        epoch: int | None = None,
        include_b_spk: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        a = self._branch_metrics(model_out["a"], batch)
        b = self._branch_metrics(model_out["b"], batch)
        fuse_cls = self._weighted_ce(model_out["fuse_logits"], batch["label"])
        fuse_supcon = self._id_supcon(model_out["fuse_feat"], batch)
        fuse_sem = self._sem_triplet(model_out["fuse_feat"], batch)
        b_spk_factor = warmup_factor(epoch, self.cfg.spk_warmup_start, self.cfg.spk_warmup_end)
        supcon_factor = warmup_factor(epoch, self.cfg.supcon_warmup_start, self.cfg.supcon_warmup_end)
        sem_factor = warmup_factor(epoch, self.cfg.sem_warmup_start, self.cfg.sem_warmup_end)
        b_spk_weight = self.cfg.b_w_spk * b_spk_factor if include_b_spk else 0.0

        total = (
            self.cfg.a_w_view * a["view"]
            + self.cfg.a_w_distill_cos * a["dcos"]
            + self.cfg.a_w_cls * a["cls"]
            + self.cfg.b_w_cls * b["cls"]
            + b_spk_weight * b["spk"]
            + self.cfg.fusion_w_cls * fuse_cls
            + (self.cfg.fusion_w_supcon * supcon_factor) * fuse_supcon
            + (self.cfg.fusion_w_sem * sem_factor) * fuse_sem
        )
        metrics = {
            "total": float(total.detach().item()),
            "a_cls": float(a["cls"].detach().item()),
            "a_view": float(a["view"].detach().item()),
            "a_dcos": float(a["dcos"].detach().item()),
            "a_dmag": float(a["dmag"].detach().item()),
            "a_spk": float(a["spk"].detach().item()),
            "b_cls": float(b["cls"].detach().item()),
            "b_view": float(b["view"].detach().item()),
            "b_dcos": float(b["dcos"].detach().item()),
            "b_dmag": float(b["dmag"].detach().item()),
            "b_spk": float(b["spk"].detach().item()),
            "b_spk_factor": float(b_spk_factor if include_b_spk else 0.0),
            "fuse_cls": float(fuse_cls.detach().item()),
            "fuse_supcon": float(fuse_supcon.detach().item()),
            "fuse_sem": float(fuse_sem.detach().item()),
            "supcon_factor": float(supcon_factor),
            "sem_factor": float(sem_factor),
        }
        return total, metrics
