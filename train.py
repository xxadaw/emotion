from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .config import CFG as BASE_CFG
from .config import CleanJointConfig, save_config
from .dataset import (
    EmotionAnchorDataset,
    StructuredBatchSampler,
    build_fixed_split,
    collate_eval_fn,
    load_noise_bank,
    make_train_collate_fn,
    resolve_path,
)
from .losses import CleanJointLoss
from .model import CleanJointModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {name: p.data.clone() for name, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    def apply(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])
        return backup

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            if name in backup:
                p.data.copy_(backup[name])

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class LinearProbe(nn.Module):
    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def lr_at_epoch(cfg: CleanJointConfig, epoch: int) -> float:
    if epoch < cfg.warmup_epochs:
        return cfg.lr * float(epoch + 1) / float(max(cfg.warmup_epochs, 1))
    if epoch < cfg.warmup_epochs + cfg.hold_epochs:
        return cfg.lr
    progress = (epoch - cfg.warmup_epochs - cfg.hold_epochs) / float(
        max(cfg.max_epochs - cfg.warmup_epochs - cfg.hold_epochs - 1, 1)
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def build_dataloaders(cfg: CleanJointConfig, preview: bool = False):
    df = pd.read_csv(resolve_path(cfg.csv_path, cfg))
    train_df, eval_df = build_fixed_split(df, cfg)
    probe_train_df = train_df
    if preview:
        train_df = train_df.head(max(cfg.anchor_batch_size, 32)).reset_index(drop=True)
        eval_df = eval_df.head(max(cfg.eval_batch_size * 2, 32)).reset_index(drop=True)
        probe_train_df = train_df

    workers = 0 if (os.name == "nt" or preview) else cfg.num_workers
    noise_bank = load_noise_bank(cfg) if cfg.num_views > 1 else []
    train_ds = EmotionAnchorDataset(train_df, cfg, mode="clean_joint_train", noise_bank=noise_bank, include_teacher=True)
    eval_ds = EmotionAnchorDataset(eval_df, cfg, mode="clean_joint_eval", noise_bank=None, include_teacher=True)
    probe_train_ds = EmotionAnchorDataset(probe_train_df.reset_index(drop=True), cfg, mode="clean_joint_probe_train", noise_bank=None, include_teacher=False)
    probe_eval_ds = EmotionAnchorDataset(eval_df, cfg, mode="clean_joint_probe_eval", noise_bank=None, include_teacher=False)
    sampler = StructuredBatchSampler(
        train_ds,
        batch_size=cfg.anchor_batch_size,
        semantic_quota=cfg.semantic_anchor_quota,
        seed=cfg.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=make_train_collate_fn(train_ds, cfg) if cfg.num_views > 1 else collate_eval_fn,
        num_workers=workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collate_eval_fn,
        num_workers=workers,
        pin_memory=True,
    )
    probe_loader_workers = workers if not preview else 0
    probe_train_loader = DataLoader(
        probe_train_ds,
        batch_size=cfg.probe_batch_size,
        shuffle=False,
        collate_fn=collate_eval_fn,
        num_workers=probe_loader_workers,
        pin_memory=True,
    )
    probe_eval_loader = DataLoader(
        probe_eval_ds,
        batch_size=cfg.probe_batch_size,
        shuffle=False,
        collate_fn=collate_eval_fn,
        num_workers=probe_loader_workers,
        pin_memory=True,
    )
    return train_loader, eval_loader, probe_train_loader, probe_eval_loader, train_df, eval_df, len(train_ds.speaker2id)


@torch.no_grad()
def preload_spec_caches(
    model: CleanJointModel,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    cfg: CleanJointConfig,
) -> None:
    if not (cfg.preload_a_spec_cache or cfg.preload_b_spec_cache):
        return

    sample_to_imu: dict[int, np.ndarray] = {}
    for dataset in (train_loader.dataset, eval_loader.dataset):
        if hasattr(dataset, "get_sample_to_imu"):
            sample_to_imu.update({int(k): v for k, v in dataset.get_sample_to_imu().items()})
    if not sample_to_imu:
        return

    batch_size = max(int(cfg.spec_cache_batch_size), 1)
    if cfg.preload_a_spec_cache:
        loaded = model.preload_a_spec_cache(sample_to_imu, device=cfg.device, batch_size=batch_size)
        print(f"Preloaded A spec cache: {loaded} samples")
    if cfg.preload_b_spec_cache:
        loaded = model.preload_b_spec_cache(sample_to_imu, device=cfg.device, batch_size=batch_size)
        print(f"Preloaded B spec cache: {loaded} samples")


def average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0].keys()}


def make_probe_class_weights(y_train: torch.Tensor, cfg: CleanJointConfig) -> torch.Tensor:
    counts = torch.ones(cfg.num_classes, dtype=torch.float32, device=y_train.device)
    counts = counts + torch.bincount(y_train, minlength=cfg.num_classes).float()
    return counts.sum() / (len(counts) * counts)


@torch.no_grad()
def extract_probe_features(
    model: CleanJointModel,
    loader: DataLoader,
    cfg: CleanJointConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats = []
    labels = []
    for batch in loader:
        batch = move_batch(batch, cfg.device)
        out = model(batch)
        feats.append(out["fuse_feat"].detach().cpu())
        labels.append(batch["label"].detach().cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def run_linear_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    cfg: CleanJointConfig,
) -> dict[str, float]:
    probe = LinearProbe(x_train.size(1), cfg.num_classes).to(cfg.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=cfg.probe_lr, weight_decay=1e-4)

    x_train = x_train.to(cfg.device)
    y_train = y_train.to(cfg.device)
    x_eval = x_eval.to(cfg.device)
    criterion = nn.CrossEntropyLoss(weight=make_probe_class_weights(y_train, cfg))

    best_metrics = {"probe_eval_acc": -1.0, "probe_eval_f1": 0.0}
    best_state = None
    patience_left = int(cfg.probe_patience)

    probe.train()
    for _ in range(cfg.probe_train_epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = probe(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        probe.eval()
        with torch.no_grad():
            pred = probe(x_eval).argmax(dim=1).cpu().numpy()
        y_eval_np = y_eval.cpu().numpy()
        metrics = {
            "probe_eval_acc": float(accuracy_score(y_eval_np, pred)),
            "probe_eval_f1": float(f1_score(y_eval_np, pred, average="macro", zero_division=0)),
        }
        if metrics["probe_eval_acc"] > best_metrics["probe_eval_acc"]:
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
            patience_left = int(cfg.probe_patience)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
        probe.train()

    if best_state is not None:
        probe.load_state_dict(best_state)
    return best_metrics


def train_one_epoch(
    model: CleanJointModel,
    criterion: CleanJointLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ema: ModelEMA | None,
    cfg: CleanJointConfig,
    epoch: int,
) -> dict[str, float]:
    model.train()
    if hasattr(loader, "batch_sampler") and hasattr(loader.batch_sampler, "set_epoch"):
        loader.batch_sampler.set_epoch(epoch)
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)

    rows = []
    preds, labels = [], []
    for batch in loader:
        batch = move_batch(batch, cfg.device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        loss, metrics = criterion(out, batch, epoch=epoch, include_b_spk=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        rows.append(metrics)
        preds.extend(out["fuse_logits"].detach().argmax(dim=-1).cpu().numpy())
        labels.extend(batch["label"].detach().cpu().numpy())

    metrics = average_metrics(rows)
    metrics["acc"] = float(accuracy_score(labels, preds)) if labels else 0.0
    metrics["f1"] = float(f1_score(labels, preds, average="macro", zero_division=0)) if labels else 0.0
    return metrics


@torch.no_grad()
def evaluate(
    model: CleanJointModel,
    criterion: CleanJointLoss,
    loader: DataLoader,
    cfg: CleanJointConfig,
    epoch: int | None = None,
) -> dict[str, float]:
    model.eval()
    rows = []
    preds, labels = [], []
    a_preds, b_preds = [], []
    gate_means, gate_stds = [], []
    for batch in loader:
        batch = move_batch(batch, cfg.device)
        out = model(batch)
        _, metrics = criterion(out, batch, epoch=epoch, include_b_spk=False)
        rows.append(metrics)
        preds.extend(out["fuse_logits"].argmax(dim=-1).cpu().numpy())
        a_preds.extend(out["a"]["spec_aux_logits"].argmax(dim=-1).cpu().numpy())
        b_preds.extend(out["b"]["spec_aux_logits"].argmax(dim=-1).cpu().numpy())
        labels.extend(batch["label"].cpu().numpy())
        gate_means.append(float(out["fuse_gate"].mean().item()))
        gate_stds.append(float(out["fuse_gate"].std().item()))

    metrics = average_metrics(rows)
    metrics["acc"] = float(accuracy_score(labels, preds))
    metrics["f1"] = float(f1_score(labels, preds, average="macro", zero_division=0))
    metrics["a_acc"] = float(accuracy_score(labels, a_preds))
    metrics["a_f1"] = float(f1_score(labels, a_preds, average="macro", zero_division=0))
    metrics["b_acc"] = float(accuracy_score(labels, b_preds))
    metrics["b_f1"] = float(f1_score(labels, b_preds, average="macro", zero_division=0))
    metrics["gate_mean"] = float(np.mean(gate_means))
    metrics["gate_std"] = float(np.mean(gate_stds))
    return metrics


def history_fields() -> list[str]:
    return [
        "epoch", "lr",
        "train_loss", "train_acc", "train_f1",
        "eval_loss", "eval_acc", "eval_f1", "best_eval_acc",
        "probe_eval_acc", "probe_eval_f1", "best_probe_eval_acc",
        "train_a_dcos", "eval_a_dcos",
        "train_b_cls", "train_b_spk", "train_b_spk_factor",
        "train_fuse_supcon", "train_fuse_sem", "train_supcon_factor", "train_sem_factor",
        "eval_a_acc", "eval_b_acc",
        "gate_mean", "gate_std",
    ]


def write_history_header(path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=history_fields()).writeheader()


def append_history(path: Path, row: dict) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=history_fields()).writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fixed clean joint model")
    parser.add_argument("mode", nargs="?", default="train", choices=["train", "preview"])
    parser.add_argument("--cfg-json", type=str, default=None)
    args = parser.parse_args()

    cfg = replace(BASE_CFG)
    if args.cfg_json:
        cfg = replace(cfg, **json.loads(args.cfg_json))
    set_seed(cfg.seed)

    preview = args.mode == "preview"
    train_loader, eval_loader, probe_train_loader, probe_eval_loader, train_df, eval_df, num_speakers = build_dataloaders(cfg, preview=preview)
    cfg.num_speakers = num_speakers
    model = CleanJointModel(cfg).to(cfg.device)
    preload_spec_caches(model, train_loader, eval_loader, cfg)
    criterion = CleanJointLoss(cfg).to(cfg.device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.use_ema else None
    total, trainable = count_params(model)

    if preview:
        batch = move_batch(next(iter(train_loader)), cfg.device)
        out = model(batch)
        loss, metrics = criterion(out, batch, epoch=0, include_b_spk=True)
        eval_metrics = evaluate(model, criterion, eval_loader, cfg, epoch=0)
        probe_metrics = {"probe_eval_acc": 0.0, "probe_eval_f1": 0.0}
        if cfg.enable_probe:
            probe_x_train, probe_y_train = extract_probe_features(model, probe_train_loader, cfg)
            probe_x_eval, probe_y_eval = extract_probe_features(model, probe_eval_loader, cfg)
            probe_metrics = run_linear_probe(probe_x_train, probe_y_train, probe_x_eval, probe_y_eval, cfg)
        print(f"CleanJoint preview params={total/1e6:.2f}M trainable={trainable/1e6:.2f}M train={len(train_df)} eval={len(eval_df)}")
        print(f"batch imu={tuple(batch['imu_raw'].shape)} a_feat={tuple(out['a']['spec_feat'].shape)} b_feat={tuple(out['b']['spec_feat'].shape)} fuse={tuple(out['fuse_feat'].shape)}")
        print(f"preview loss={float(loss.item()):.4f} metrics={metrics}")
        print(f"preview eval acc={eval_metrics['acc']:.4f} a_dcos={eval_metrics['a_dcos']:.4f}")
        print(f"preview probe={probe_metrics}")
        return

    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg)
    history_path = cfg.run_dir / "history.csv"
    write_history_header(history_path)
    print(
        f"CleanJoint run={cfg.experiment_name} | fixed A=v1hybridf_patchmerge_s1 distill, "
        f"B={getattr(cfg, 'b_encoder_type', 'fpn1')} cls+grl | fusion={cfg.fusion_type} | ls={cfg.label_smoothing:.2f} | "
        f"train={len(train_df)} eval={len(eval_df)} | params={total/1e6:.2f}M trainable={trainable/1e6:.2f}M | "
        f"freeze_a={bool(cfg.freeze_a)} a_init={model.a_init_report or 'random'}"
    )

    best_eval_acc = -1.0
    best_probe_acc = -1.0
    bad_epochs = 0
    for epoch in range(cfg.max_epochs):
        lr = lr_at_epoch(cfg, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr

        train_metrics = train_one_epoch(model, criterion, train_loader, optimizer, ema, cfg, epoch)
        backup = ema.apply(model) if ema is not None else None
        try:
            eval_metrics = evaluate(model, criterion, eval_loader, cfg, epoch=epoch)
            probe_metrics = {"probe_eval_acc": 0.0, "probe_eval_f1": 0.0}
            if cfg.enable_probe:
                probe_x_train, probe_y_train = extract_probe_features(model, probe_train_loader, cfg)
                probe_x_eval, probe_y_eval = extract_probe_features(model, probe_eval_loader, cfg)
                probe_metrics = run_linear_probe(probe_x_train, probe_y_train, probe_x_eval, probe_y_eval, cfg)
        finally:
            if ema is not None and backup is not None:
                ema.restore(model, backup)

        improved = eval_metrics["acc"] > best_eval_acc
        best_eval_acc = max(best_eval_acc, eval_metrics["acc"])
        best_probe_acc = max(best_probe_acc, probe_metrics["probe_eval_acc"])
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_metrics["total"],
            "train_acc": train_metrics["acc"],
            "train_f1": train_metrics["f1"],
            "eval_loss": eval_metrics["total"],
            "eval_acc": eval_metrics["acc"],
            "eval_f1": eval_metrics["f1"],
            "best_eval_acc": best_eval_acc,
            "probe_eval_acc": probe_metrics["probe_eval_acc"],
            "probe_eval_f1": probe_metrics["probe_eval_f1"],
            "best_probe_eval_acc": best_probe_acc,
            "train_a_dcos": train_metrics["a_dcos"],
            "eval_a_dcos": eval_metrics["a_dcos"],
            "train_b_cls": train_metrics["b_cls"],
            "train_b_spk": train_metrics["b_spk"],
            "train_b_spk_factor": train_metrics["b_spk_factor"],
            "train_fuse_supcon": train_metrics["fuse_supcon"],
            "train_fuse_sem": train_metrics["fuse_sem"],
            "train_supcon_factor": train_metrics["supcon_factor"],
            "train_sem_factor": train_metrics["sem_factor"],
            "eval_a_acc": eval_metrics["a_acc"],
            "eval_b_acc": eval_metrics["b_acc"],
            "gate_mean": eval_metrics["gate_mean"],
            "gate_std": eval_metrics["gate_std"],
        }
        append_history(history_path, row)
        print(
            f"{epoch:>3d} lr={lr:.2e} | "
            f"loss {train_metrics['total']:.3f}/{eval_metrics['total']:.3f} | "
            f"acc tr/eval/best {train_metrics['acc']:.4f}/{eval_metrics['acc']:.4f}/{best_eval_acc:.4f} | "
            f"probe {probe_metrics['probe_eval_acc']:.4f}/{best_probe_acc:.4f} | "
            f"a_cos {train_metrics['a_dcos']:.4f}/{eval_metrics['a_dcos']:.4f} | "
            f"branch a/b {eval_metrics['a_acc']:.4f}/{eval_metrics['b_acc']:.4f} | "
            f"b_spk_factor {train_metrics['b_spk_factor']:.2f} | "
            f"fuse_id/sem {train_metrics['fuse_supcon']:.3f}/{train_metrics['fuse_sem']:.3f} "
            f"fac {train_metrics['supcon_factor']:.2f}/{train_metrics['sem_factor']:.2f} | "
            f"gate {eval_metrics['gate_mean']:.3f}+/-{eval_metrics['gate_std']:.3f}"
        )

        ckpt = {
            "model": model.state_dict(),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "epoch": epoch,
            "cfg": cfg.to_dict(),
            "train_metrics": train_metrics,
            "eval_metrics": eval_metrics,
            "probe_metrics": probe_metrics,
        }
        torch.save(ckpt, cfg.run_dir / "last.pt")
        if improved:
            torch.save(ckpt, cfg.run_dir / "best_eval.pt")
        primary_metric = probe_metrics["probe_eval_acc"] if cfg.probe_primary_metric else eval_metrics["acc"]
        best_primary = best_probe_acc if cfg.probe_primary_metric else best_eval_acc
        if abs(primary_metric - best_primary) < 1e-12:
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                stop_name = "probe_acc" if cfg.probe_primary_metric else "eval_acc"
                print(f"Early stop by {stop_name}: best={best_primary:.4f}")
                break


if __name__ == "__main__":
    main()
