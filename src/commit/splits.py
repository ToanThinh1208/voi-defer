"""Group-disjoint outer folds and inner roles.

Roles inside the training part of an outer fold:
    backbone_train / backbone_val : fit the classifier (frame level, all frames)
    policy                        : fit the stopping policies on *out-of-sample* logits
With ``crossfit_k > 0`` the policy set is replaced by K cross-fitted parts, so every
training track gets out-of-sample logits and the policy sees ~3x more tracks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _sgkf(y, groups, n_splits, seed):
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups)


def assign_splits(tracks: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sp = cfg.get("split", {})
    n_folds = int(sp.get("outer_folds", 3))
    seed = int(sp.get("seed", 17))
    policy_frac = float(sp.get("policy_fraction", 0.30))
    val_frac = float(sp.get("val_fraction", 0.15))
    crossfit_k = int(sp.get("crossfit_k", 0))

    df = tracks.copy().reset_index(drop=True)
    y = df["class_id"].to_numpy()
    g = df["group_id"].astype(str).to_numpy()
    df["outer_fold"] = -1
    for f, (_, te) in enumerate(_sgkf(y, g, n_folds, seed)):
        df.loc[te, "outer_fold"] = f

    for f in range(n_folds):
        col = f"role_f{f}"
        df[col] = "test"
        tr = np.flatnonzero(df["outer_fold"].to_numpy() != f)
        if crossfit_k > 0:
            df.loc[tr, col] = "train"
            df[f"cf_f{f}"] = -1
            for k, (_, part) in enumerate(_sgkf(y[tr], g[tr], crossfit_k, seed + 101 + f)):
                df.loc[tr[part], f"cf_f{f}"] = k
            continue
        n_pol = max(2, int(round(1.0 / policy_frac)))
        _, pol = next(iter(_sgkf(y[tr], g[tr], n_pol, seed + 101 + f)))
        df.loc[tr, col] = "backbone_train"
        df.loc[tr[pol], col] = "policy"
        bb = tr[np.isin(tr, tr[pol], invert=True)]
        n_val = max(2, int(round(1.0 / val_frac)))
        _, va = next(iter(_sgkf(y[bb], g[bb], n_val, seed + 202 + f)))
        df.loc[bb[va], col] = "backbone_val"
    return df


def training_runs(splits: pd.DataFrame, fold: int, cfg: dict) -> list[dict]:
    """Backbone training jobs for one outer fold.

    Each job: tracks to train on, tracks for early stopping, tracks to infer logits for.
    The union of ``infer`` over jobs covers the policy set and the test fold exactly once.
    """
    role = splits[f"role_f{fold}"]
    ids = splits["track_id"].to_numpy()
    test = ids[role.to_numpy() == "test"]
    crossfit_k = int(cfg.get("split", {}).get("crossfit_k", 0))
    val_frac = float(cfg.get("split", {}).get("val_fraction", 0.15))
    rng = np.random.default_rng(int(cfg.get("split", {}).get("seed", 17)) + fold)

    def _holdout(pool_mask):
        pool = splits[pool_mask]
        groups = np.array(pool["group_id"].unique(), dtype=object)
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_frac)))
        val_groups = set(groups[:n_val])
        val = pool["group_id"].isin(val_groups).to_numpy()
        return pool["track_id"].to_numpy()[~val], pool["track_id"].to_numpy()[val]

    if crossfit_k <= 0:
        return [{
            "name": "main",
            "train": ids[role.to_numpy() == "backbone_train"],
            "val": ids[role.to_numpy() == "backbone_val"],
            "infer": {"policy": ids[role.to_numpy() == "policy"], "test": test},
        }]
    jobs = []
    cf = splits[f"cf_f{fold}"].to_numpy()
    train_mask = role.to_numpy() == "train"
    for k in range(crossfit_k):
        tr, va = _holdout(train_mask & (cf != k))
        jobs.append({"name": f"cf{k}", "train": tr, "val": va,
                     "infer": {"policy": ids[train_mask & (cf == k)]}})
    tr, va = _holdout(train_mask)
    jobs.append({"name": "main", "train": tr, "val": va, "infer": {"test": test}})
    return jobs
