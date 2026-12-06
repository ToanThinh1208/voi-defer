"""Backbone zoo, frame-level training and logit extraction (timm)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> timm id, input size, lr, weight decay, batch size
BACKBONES: dict[str, dict] = {
    "resnet18":        {"timm": "resnet18.tv_in1k", "size": 64, "lr": 3e-4, "wd": 1e-4, "bs": 128},
    "resnet50":        {"timm": "resnet50.tv2_in1k", "size": 96, "lr": 3e-4, "wd": 1e-4, "bs": 128},
    "mobilenetv3":     {"timm": "mobilenetv3_large_100.ra_in1k", "size": 96, "lr": 1e-3, "wd": 1e-5, "bs": 128},
    "efficientnet_b0": {"timm": "efficientnet_b0.ra_in1k", "size": 96, "lr": 1e-3, "wd": 1e-5, "bs": 128},
    "convnext_tiny":   {"timm": "convnext_tiny.fb_in22k_ft_in1k", "size": 96, "lr": 1e-4, "wd": 0.05, "bs": 96},
    "vit_small":       {"timm": "vit_small_patch16_224.augreg_in21k_ft_in1k", "size": 112, "lr": 1e-4, "wd": 0.05, "bs": 96},
    "dinov2_small":    {"timm": "vit_small_patch14_dinov2.lvd142m", "size": 112, "lr": 5e-5, "wd": 0.05, "bs": 96},
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def spec(name: str, cfg: dict) -> dict:
    s = dict(BACKBONES[name])
    s.update(cfg.get("backbone_overrides", {}).get(name, {}))
    return s


def make_model(name: str, num_classes: int, cfg: dict, pretrained: bool = True) -> nn.Module:
    import timm

    s = spec(name, cfg)
    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if "vit" in s["timm"]:
        kwargs["img_size"] = s["size"]           # timm resamples position embeddings
    return timm.create_model(s["timm"], **kwargs)


class GPUAug(nn.Module):
    """Cheap batch augmentation on GPU: random resized crop, brightness/contrast, rotation.

    No horizontal flip: arrows and some signs are mirror-sensitive.
    """

    def __init__(self, size: int, train: bool):
        super().__init__()
        self.size, self.train_mode = size, train

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
        if self.train_mode:
            b = x.shape[0]
            scale = torch.empty(b, device=x.device).uniform_(0.85, 1.0)
            ang = torch.empty(b, device=x.device).uniform_(-10, 10) * math.pi / 180
            tx = torch.empty(b, device=x.device).uniform_(-0.08, 0.08)
            ty = torch.empty(b, device=x.device).uniform_(-0.08, 0.08)
            cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
            theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
            grid = F.affine_grid(theta, list(x.shape[:2]) + [self.size, self.size], align_corners=False)
            x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
            br = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
            ct = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - m) * ct + m) * br
            x = x.clamp(0, 1)
        elif x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x - MEAN.to(x.device)) / STD.to(x.device)


def _batches(idx: np.ndarray, bs: int, shuffle: bool, rng: np.random.Generator):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def _load(crops: np.ndarray, rows: np.ndarray, device) -> torch.Tensor:
    order = np.argsort(rows)                       # sorted reads from the memmap
    x = torch.from_numpy(np.ascontiguousarray(crops[rows[order]]))
    inv = torch.empty_like(torch.from_numpy(order))
    inv[torch.from_numpy(order)] = torch.arange(len(order))
    return x[inv].to(device, non_blocking=True)


def frame_rows(frames_df: pd.DataFrame, track_ids) -> np.ndarray:
    return np.flatnonzero(frames_df["track_id"].isin(set(track_ids)).to_numpy())


def train_backbone(name: str, crops: np.ndarray, frames_df: pd.DataFrame, train_ids, val_ids,
                   num_classes: int, cfg: dict, seed: int, device: str, log=print) -> nn.Module:
    t_cfg = cfg.get("train", {})
    s = spec(name, cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pretrained = bool(t_cfg.get("pretrained", True))
    model = make_model(name, num_classes, cfg, pretrained=pretrained).to(device)
    labels = torch.as_tensor(frames_df["class_id"].to_numpy().copy(), dtype=torch.long)
    tr_rows, va_rows = frame_rows(frames_df, train_ids), frame_rows(frames_df, val_ids)
    epochs = int(t_cfg.get("epochs", 20))
    patience = int(t_cfg.get("patience", 4))
    bs = int(t_cfg.get("batch_size", s["bs"]))
    opt = torch.optim.AdamW(model.parameters(), lr=float(s["lr"]), weight_decay=float(s["wd"]))
    steps = epochs * max(1, math.ceil(len(tr_rows) / bs))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / steps))))
    use_amp = device.startswith("cuda") and bool(t_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug_tr, aug_ev = GPUAug(s["size"], True), GPUAug(s["size"], False)
    ls = float(t_cfg.get("label_smoothing", 0.05))
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        t0, n, loss_sum = time.time(), 0, 0.0
        for b in _batches(tr_rows, bs, True, rng):
            x = aug_tr(_load(crops, b, device))
            y = labels[b].to(device)
            with torch.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(b)
            n += len(b)
        acc = _accuracy(model, crops, va_rows, labels, aug_ev, bs, device, use_amp) if len(va_rows) else 0.0
        log(f"[{name} seed={seed}] epoch {ep + 1}/{epochs} loss={loss_sum / max(n, 1):.4f} "
            f"val_frame_acc={acc:.4f} ({time.time() - t0:.0f}s)")
        if acc > best + 1e-6:
            best, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_val_acc = best
    return model


@torch.no_grad()
def _accuracy(model, crops, rows, labels, aug, bs, device, use_amp) -> float:
    logits = predict(model, crops, rows, aug, bs, device, use_amp)
    return float((logits.argmax(1) == labels[rows].numpy()).mean())


@torch.no_grad()
def predict(model, crops, rows, aug, bs, device, use_amp) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        with torch.autocast("cuda", enabled=use_amp):
            out.append(model(aug(_load(crops, b, device))).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 1), np.float32)


def infer_logits(model, name, crops, frames_df, track_ids, cfg, device) -> tuple[np.ndarray, np.ndarray]:
    s = spec(name, cfg)
    rows = frame_rows(frames_df, track_ids)
    use_amp = device.startswith("cuda") and bool(cfg.get("train", {}).get("amp", True))
    return rows, predict(model, crops, rows, GPUAug(s["size"], False), 256, device, use_amp)


@torch.no_grad()
def throughput(name: str, num_classes: int, cfg: dict, device: str, reps: int = 30) -> dict:
    """Per-call cost (ms) at batch 1, the unit a stopping policy pays per observation."""
    s = spec(name, cfg)
    model = make_model(name, num_classes, cfg, pretrained=False).to(device).eval()
    x = torch.randn(1, 3, s["size"], s["size"], device=device)
    use_amp = device.startswith("cuda")
    for _ in range(5):
        with torch.autocast("cuda", enabled=use_amp):
            model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.autocast("cuda", enabled=use_amp):
            model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    return {"backbone": name, "input": s["size"], "params_m": round(params, 2),
            "ms_b1_median": float(np.median(ts)), "ms_b1_p95": float(np.percentile(ts, 95))}


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
