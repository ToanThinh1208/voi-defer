"""Anytime track model: per-frame CNN + causal attentive pooling of features.

At observation t the model sees frames 0..t only and outputs class logits for the track
("prefix logits"). Training combines three losses on randomly sampled sub-sequences:

    frame    : cross-entropy of a per-frame head (keeps a frame-level baseline in the
               same network and stabilises the backbone)
    anytime  : cross-entropy of the prefix head at *every* t (be right as early as possible)
    distill  : KL(stopgrad p_last || p_t) - pull early prefixes towards the posterior of
               the longest prefix seen in training (self-distillation from the future view)

Inference writes two logit sets per frame row: prefix logits (aggregated evidence, used
directly by the stopping policies) and per-frame logits (for the mean-logit baseline).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import GPUAug, _load, spec, train_backbone


class TrackModel(nn.Module):
    def __init__(self, name: str, num_classes: int, cfg: dict, pretrained: bool = True):
        super().__init__()
        import timm

        s = spec(name, cfg)
        kwargs = {"pretrained": pretrained, "num_classes": 0}
        if "vit" in s["timm"]:
            kwargs["img_size"] = s["size"]
        self.backbone = timm.create_model(s["timm"], **kwargs)
        d = self.backbone.num_features
        self.frame_head = nn.Linear(d, num_classes)
        self.score = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.score[2].weight)          # start as a causal *mean* of features
        nn.init.zeros_(self.score[2].bias)
        self.prefix_head = nn.Linear(d, num_classes)

    def warm_start(self, frame_model: nn.Module) -> None:
        """Copy a trained frame classifier: backbone, frame head and prefix head (= its classifier)."""
        clf = frame_model.get_classifier()
        with torch.no_grad():
            for head in (self.frame_head, self.prefix_head):
                head.weight.copy_(clf.weight)
                head.bias.copy_(clf.bias)
        frame_model.reset_classifier(0)
        self.backbone = frame_model

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def pool(self, f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Causal attentive pooling. f: [B, L, D], mask: [B, L] (1 = valid). Returns [B, L, D]."""
        s = self.score(f).squeeze(-1).float()                     # [B, L]
        s = torch.where(mask > 0, s, torch.full_like(s, -1e4))
        run_max = torch.cummax(s, dim=1).values                    # stable cumulative softmax
        # weights relative to the running max at each prefix end: w_i * exp(-m_t)
        e = torch.exp(s.unsqueeze(1) - run_max.unsqueeze(2))      # [B, t, i]
        causal = torch.tril(torch.ones(s.shape[1], s.shape[1], device=f.device))
        e = e * causal.unsqueeze(0) * mask.unsqueeze(1)
        w = e / e.sum(-1, keepdim=True).clamp_min(1e-12)
        return torch.bmm(w.to(f.dtype), f)

    def forward_tracks(self, f: torch.Tensor, mask: torch.Tensor):
        pooled = self.pool(f, mask)
        return self.frame_head(f), self.prefix_head(pooled)


def _track_index(frames_df: pd.DataFrame, track_ids) -> list[np.ndarray]:
    sub = frames_df[frames_df["track_id"].isin(set(track_ids))]
    return [g.sort_values("t").index.to_numpy() for _, g in sub.groupby("track_id", sort=True)]


def _sample(rows: np.ndarray, max_len: int, rng: np.random.Generator) -> np.ndarray:
    """A *prefix* of the track, as seen at inference: frames 0, k, 2k, ... (random stride k).

    Inference prefixes are the first t+1 consecutive observations, so training must show
    short early prefixes too; a random stride lets one sample also cover later views.
    """
    T = len(rows)
    max_stride = max(1, int(np.ceil(T / max_len)))
    k = int(rng.integers(1, max_stride + 1))
    seq = rows[::k][:max_len]
    n = int(rng.integers(max(1, len(seq) // 2), len(seq) + 1))   # random prefix length
    return seq[:n]


def _batch_tracks(model, aug, crops, seqs, device, labels):
    L = max(len(s) for s in seqs)
    flat = np.concatenate(seqs)
    x = aug(_load(crops, flat, device))
    f = model.features(x)
    D = f.shape[-1]
    out = torch.zeros(len(seqs), L, D, device=device, dtype=f.dtype)
    mask = torch.zeros(len(seqs), L, device=device)
    y = torch.zeros(len(seqs), dtype=torch.long, device=device)
    k = 0
    for i, s in enumerate(seqs):
        out[i, :len(s)] = f[k:k + len(s)]
        mask[i, :len(s)] = 1
        y[i] = labels[s[0]]
        k += len(s)
    return out, mask, y


def _freeze_bn(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def train_track_model(name, crops, frames_df, train_ids, val_ids, num_classes, cfg, seed, device, log=print):
    """Stage 1: the usual frame classifier. Stage 2: fine-tune it as an anytime track model.

    Stage 2 starts from a causal mean of frame features read by the frame classifier, so the
    initial prefix prediction is a feature-level version of the mean-logit baseline; the
    best validation epoch (including epoch 0) is kept.
    """
    t_cfg, m_cfg = cfg.get("train", {}), cfg.get("model", {})
    s = spec(name, cfg)
    labels = torch.as_tensor(frames_df["class_id"].to_numpy().copy(), dtype=torch.long)
    frame_model = train_backbone(name, crops, frames_df, train_ids, val_ids, num_classes, cfg, seed, device, log)
    stage1_val = getattr(frame_model, "best_val_acc", None)
    torch.manual_seed(seed + 7)
    rng = np.random.default_rng(seed + 7)
    model = TrackModel(name, num_classes, cfg, pretrained=False)
    model.warm_start(frame_model)
    model = model.to(device)
    tr, va = _track_index(frames_df, train_ids), _track_index(frames_df, val_ids)
    max_len = int(m_cfg.get("max_len", 12))
    tracks_per_batch = int(m_cfg.get("tracks_per_batch", max(8, s["bs"] // max_len)))
    w_frame, w_any, w_dist = (float(m_cfg.get(k, d)) for k, d in
                              (("w_frame", 1.0), ("w_anytime", 1.0), ("w_distill", 1.0)))
    epochs = int(m_cfg.get("epochs", 12))
    patience = int(m_cfg.get("patience", 4))
    lr = float(s["lr"])
    params = [{"params": model.backbone.parameters(), "lr": lr * float(m_cfg.get("backbone_lr_mult", 0.1))},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")],
               "lr": lr * float(m_cfg.get("head_lr_mult", 1.0))}]
    opt = torch.optim.AdamW(params, weight_decay=float(s["wd"]))
    steps = epochs * max(1, math.ceil(len(tr) / tracks_per_batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(1.0, i / steps))))
    use_amp = device.startswith("cuda") and bool(t_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug_tr, aug_ev = GPUAug(s["size"], True), GPUAug(s["size"], False)
    ls = float(t_cfg.get("label_smoothing", 0.05))
    best = _anytime_acc(model, crops, frames_df, va, labels, aug_ev, device, use_amp) if va else 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log(f"[{name}+track seed={seed}] stage-2 start val_anytime_acc={best:.4f} (stage-1 frame val {stage1_val})")
    bad = 0
    for ep in range(epochs):
        model.train()
        _freeze_bn(model.backbone)
        t0, tot, n = time.time(), 0.0, 0
        order = rng.permutation(len(tr))
        for i in range(0, len(order), tracks_per_batch):
            seqs = [_sample(tr[j], max_len, rng) for j in order[i:i + tracks_per_batch]]
            with torch.autocast("cuda", enabled=use_amp):
                f, mask, y = _batch_tracks(model, aug_tr, crops, seqs, device, labels)
                fl, pl = model.forward_tracks(f, mask)
            fl, pl = fl.float(), pl.float()
            m = mask.bool()
            yy = y[:, None].expand_as(mask)[m]
            loss = w_frame * F.cross_entropy(fl[m], yy, label_smoothing=ls)
            loss = loss + w_any * F.cross_entropy(pl[m], yy, label_smoothing=ls)
            if w_dist > 0:
                last = (mask.sum(1).long() - 1)
                teacher = F.softmax(pl[torch.arange(len(seqs)), last].detach(), -1)
                kl = F.kl_div(F.log_softmax(pl, -1), teacher[:, None, :].expand_as(pl), reduction="none").sum(-1)
                loss = loss + w_dist * kl[m].mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(seqs)
            n += len(seqs)
        acc = _anytime_acc(model, crops, frames_df, va, labels, aug_ev, device, use_amp) if va else 0.0
        log(f"[{name}+track seed={seed}] epoch {ep + 1}/{epochs} loss={tot / max(n, 1):.4f} "
            f"val_anytime_acc={acc:.4f} ({time.time() - t0:.0f}s)")
        if acc > best + 1e-6:
            best, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.best_val_acc = best
    model.stage1_val_acc = stage1_val
    return model


@torch.no_grad()
def _run_tracks(model, crops, tracks, aug, device, use_amp, frames_per_batch=512):
    """Exact causal inference on whole tracks. Returns rows, prefix logits, frame logits."""
    model.eval()
    rows_all, pre_all, fr_all = [], [], []
    i = 0
    while i < len(tracks):
        batch, n = [], 0
        while i < len(tracks) and (not batch or n + len(tracks[i]) <= frames_per_batch):
            batch.append(tracks[i])
            n += len(tracks[i])
            i += 1
        with torch.autocast("cuda", enabled=use_amp):
            f, mask, _ = _batch_tracks(model, aug, crops, batch, device,
                                       torch.zeros(int(max(r.max() for r in batch)) + 1, dtype=torch.long))
            fl, pl = model.forward_tracks(f, mask)
        for b, rows in enumerate(batch):
            rows_all.append(rows)
            pre_all.append(pl[b, :len(rows)].float().cpu().numpy())
            fr_all.append(fl[b, :len(rows)].float().cpu().numpy())
    if not rows_all:
        return np.zeros(0, int), np.zeros((0, 1)), np.zeros((0, 1))
    return np.concatenate(rows_all), np.concatenate(pre_all), np.concatenate(fr_all)


def _anytime_acc(model, crops, frames_df, tracks, labels, aug, device, use_amp) -> float:
    rows, pre, _ = _run_tracks(model, crops, tracks, aug, device, use_amp)
    return float((pre.argmax(1) == labels[rows].numpy()).mean())


def infer_track_logits(model, name, crops, frames_df, track_ids, cfg, device):
    s = spec(name, cfg)
    use_amp = device.startswith("cuda") and bool(cfg.get("train", {}).get("amp", True))
    return _run_tracks(model, crops, _track_index(frames_df, track_ids), GPUAug(s["size"], False), device, use_amp)
