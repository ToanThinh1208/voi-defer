"""Stopping policies: when should the system commit to a label for an approaching object?

Every policy is a *score* per (track, t) computed only from observations 0..t; the
policy commits at the first t whose score reaches a threshold, and is forced to commit
at the last available frame. Sweeping the threshold traces an accuracy-latency curve.

Policies
    fixed       commit after exactly k observations (score = t)
    confidence  max softmax of the aggregated evidence
    margin      top-1 minus top-2 probability of the aggregated evidence
    stable      number of consecutive frames whose own argmax equals the aggregated argmax
    cn          learned P(correct if we commit now)                    (ablation)
    rac         repair-aware commit (ours): a - max(0, b - a), where
                a = P(correct now), b = P(correct after H more frames).
                It commits early on tracks that are uncertain *but not repairable*,
                and waits only where waiting is predicted to change the answer.
Each learned policy exists with probability-only features and with geometry
(+box area, area growth, speed when available): the size question of the old paper
becomes an ablation of a positive method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROB_FEATS = ["p_max", "margin", "entropy", "p_max_cur", "margin_cur", "d_margin",
              "run_len", "agree_frac", "t_log"]
GEO_FEATS = ["log_area", "d_log_area", "growth_total"]
SPEED_FEATS = ["speed"]


# --------------------------------------------------------------------------------------
# evidence aggregation and per-step features (causal: only frames <= t)
# --------------------------------------------------------------------------------------
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def aggregate(logits: np.ndarray, mode: str = "mean", ema: float = 0.5) -> np.ndarray:
    if mode == "last":
        return logits.copy()
    if mode == "mean":
        return np.cumsum(logits, axis=0) / np.arange(1, len(logits) + 1)[:, None]
    if mode == "ema":
        out = np.empty_like(logits)
        out[0] = logits[0]
        for t in range(1, len(logits)):
            out[t] = ema * logits[t] + (1 - ema) * out[t - 1]
        return out
    raise ValueError(mode)


def _top2(p: np.ndarray):
    s = np.sort(p, axis=-1)
    return s[:, -1], s[:, -1] - s[:, -2]


def track_steps(track_id: str, logits: np.ndarray, label: int, log_area: np.ndarray,
                speed: np.ndarray, elapsed: np.ndarray, agg: str, horizon: int,
                group_id: str = "", agg_logits: np.ndarray | None = None) -> pd.DataFrame:
    """``logits`` are per-frame logits. ``agg_logits`` (optional) are causal prefix logits
    produced by a track model; when given they replace the hand-made aggregation."""
    T, C = logits.shape
    za = aggregate(logits, agg) if agg_logits is None else agg_logits
    pa, pc = _softmax(za), _softmax(logits)
    pred = pa.argmax(1)
    cur = pc.argmax(1)
    p_max, margin = _top2(pa)
    p_max_cur, margin_cur = _top2(pc)
    ent = -(pa * np.log(np.clip(pa, 1e-12, 1))).sum(1) / np.log(max(C, 2))
    same = cur == pred
    run = np.zeros(T)
    for t in range(T):
        run[t] = (run[t - 1] + 1) if (t > 0 and same[t] and pred[t] == pred[t - 1]) else float(same[t])
    agree = np.array([(cur[:t + 1] == pred[t]).mean() for t in range(T)])
    d_margin = np.concatenate([[0.0], np.diff(margin)])
    la = np.asarray(log_area, float)
    d_la = np.concatenate([[0.0], np.diff(la)])
    # smoothed growth over the last 3 observations (causal)
    d_la_s = np.array([d_la[max(1, t - 2):t + 1].mean() if t > 0 else 0.0 for t in range(T)])
    correct = (pred == label).astype(int)
    h_idx = np.minimum(np.arange(T) + horizon, T - 1)
    return pd.DataFrame({
        "track_id": track_id, "t": np.arange(T), "T": T, "label": label, "pred": pred,
        "correct": correct, "correct_cur": (cur == label).astype(int), "correct_h": correct[h_idx], "correct_end": correct[-1],
        "p_max": p_max, "margin": margin, "entropy": ent, "p_max_cur": p_max_cur,
        "margin_cur": margin_cur, "d_margin": d_margin, "run_len": run, "agree_frac": agree,
        "t_log": np.log1p(np.arange(T)), "log_area": la, "d_log_area": d_la_s,
        "growth_total": la - la[0], "speed": np.asarray(speed, float),
        "elapsed": np.asarray(elapsed, float),
        "group_id": group_id,
    })


def build_steps(frames_df: pd.DataFrame, rows: np.ndarray, logits: np.ndarray, cfg: dict,
                agg_logits: np.ndarray | None = None) -> pd.DataFrame:
    p_cfg = cfg.get("policy", {})
    agg = p_cfg.get("aggregate", "mean")
    horizon = int(p_cfg.get("horizon", 5))
    sub = frames_df.iloc[rows].assign(_r=np.arange(len(rows)))
    parts = []
    for tid, g in sub.sort_values(["track_id", "t"]).groupby("track_id", sort=True):
        r = g["_r"].to_numpy()
        parts.append(track_steps(tid, logits[r], int(g["class_id"].iloc[0]),
                                 g["log_area"].to_numpy(), g["speed"].to_numpy(),
                                 g["elapsed"].to_numpy(), agg, horizon,
                                 str(g["group_id"].iloc[0]),
                                 None if agg_logits is None else agg_logits[r]))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------------------
def _fit_prob(X: np.ndarray, y: np.ndarray, w: np.ndarray, kind: str, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if len(np.unique(y)) < 2:
        const = float(y.mean()) if len(y) else 0.5
        return lambda Z: np.full(len(Z), const)
    if kind == "logistic":
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X, y, logisticregression__sample_weight=w)
    else:
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                           l2_regularization=1.0, min_samples_leaf=20,
                                           random_state=seed)
        m.fit(X, y, sample_weight=w)
    return lambda Z: m.predict_proba(Z)[:, 1]


def feature_set(name: str, steps: pd.DataFrame) -> list[str]:
    cols = list(PROB_FEATS)
    if name.endswith("+geo"):
        cols += GEO_FEATS
        if steps["speed"].notna().any():
            cols += SPEED_FEATS
    return cols


def learned_policies(cfg: dict) -> list[str]:
    return cfg.get("policy", {}).get(
        "learned", ["cn", "cn+geo", "rac", "rac+geo", "rac-logit+geo"])


LEARNED_PREFIXES = ("cn", "rac")


def is_learned(name: str) -> bool:
    return name.split("+")[0].split("-")[0] in LEARNED_PREFIXES


class Scorer:
    """Fit on policy-train steps, score any steps table."""

    def __init__(self, name: str, seed: int = 0):
        self.name, self.seed = name, seed

    def oof_scores(self, steps: pd.DataFrame, k: int = 5) -> np.ndarray:
        """Out-of-fold scores on the policy tracks (grouped by source group).

        Thresholds must be calibrated on scores the model has not been fitted on;
        in-sample scores are over-confident and shift the realised test latency.
        """
        if not is_learned(self.name):
            return self.score(steps)
        from sklearn.model_selection import GroupKFold

        groups = steps["group_id"].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        out = np.empty(len(steps))
        if n_groups < 2:
            return Scorer(self.name, self.seed).fit(steps).score(steps)
        for tr, te in GroupKFold(n_splits=min(k, n_groups)).split(steps, groups=groups):
            m = Scorer(self.name, self.seed).fit(steps.iloc[tr])
            out[te] = m.score(steps.iloc[te])
        return out

    def fit(self, steps: pd.DataFrame) -> "Scorer":
        if self.name in ("fixed", "confidence", "margin", "stable"):
            return self
        base = self.name.split("+")[0]
        kind = "logistic" if "-logit" in base else "gbdt"
        self.cols = feature_set(self.name, steps)
        X = steps[self.cols].fillna(0.0).to_numpy()
        w = 1.0 / steps["T"].to_numpy()
        self.a = _fit_prob(X, steps["correct"].to_numpy(), w, kind, self.seed)
        if base.startswith("rac"):
            self.b = _fit_prob(X, steps["correct_h"].to_numpy(), w, kind, self.seed)
        return self

    def score(self, steps: pd.DataFrame) -> np.ndarray:
        n = self.name
        if n == "fixed":
            return steps["t"].to_numpy(float)
        if n == "confidence":
            return steps["p_max"].to_numpy()
        if n == "margin":
            return steps["margin"].to_numpy()
        if n == "stable":
            return steps["run_len"].to_numpy()
        X = steps[self.cols].fillna(0.0).to_numpy()
        a = self.a(X)
        if n.split("+")[0].startswith("rac"):
            b = self.b(X)
            return a - np.maximum(0.0, b - a)
        return a


# --------------------------------------------------------------------------------------
# stopping for many thresholds at once
# --------------------------------------------------------------------------------------
def stop_index(steps: pd.DataFrame, score: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """[n_tracks, n_thresholds] index (row in ``steps``) where each track commits."""
    starts = np.flatnonzero(steps["t"].to_numpy() == 0)
    ends = np.append(starts[1:], len(steps))
    out = np.empty((len(starts), len(thresholds)), dtype=np.int64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        cm = np.maximum.accumulate(score[s:e])
        k = np.searchsorted(cm, thresholds, side="left")   # first t with cummax >= thr
        out[i] = s + np.minimum(k, e - s - 1)
    return out


def curve(steps: pd.DataFrame, stop: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    corr = steps["correct"].to_numpy()[stop]
    t = steps["t"].to_numpy()[stop]
    T = steps["T"].to_numpy()[stop]
    el = steps["elapsed"].to_numpy()[stop]
    return pd.DataFrame({
        "threshold": thresholds,
        "accuracy": corr.mean(0),
        "calls": (t + 1).mean(0),
        "norm_latency": (t / np.maximum(T - 1, 1)).mean(0),
        "elapsed": el.mean(0),
    })


def default_thresholds(name: str, train_scores: np.ndarray, max_t: int, n: int = 101) -> np.ndarray:
    if name in ("fixed", "stable"):
        return np.arange(0, max_t + 2, dtype=float)
    q = np.quantile(train_scores, np.linspace(0, 1, n))
    return np.unique(np.concatenate([[-np.inf], q, [np.inf]]))


def oracle(steps: pd.DataFrame) -> dict:
    """Commit at the earliest correct frame (or immediately if never correct)."""
    accs, calls = [], []
    for _, g in steps.groupby("track_id", sort=False):
        c = g["correct"].to_numpy()
        k = int(np.argmax(c)) if c.any() else 0
        accs.append(c[k])
        calls.append(k + 1)
    return {"accuracy": float(np.mean(accs)), "calls": float(np.mean(calls))}
