"""Honest accuracy-latency evaluation of stopping policies.

For every (backbone, seed, outer fold) the policy is fitted on the *policy* tracks and a
threshold is calibrated on the same tracks to meet a latency budget B (mean classifier
calls per track). That threshold is then applied unchanged to the test fold. Test
tracks of the three folds are pooled (each track appears once per seed).

Outputs per (backbone, seed, policy, budget): per-track correctness and calls, from
which tables, curves and paired cluster-bootstrap contrasts are computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .policies import Scorer, curve, default_thresholds, oracle, stop_index


def _pick(train_curve: pd.DataFrame, budget: float) -> int:
    ok = train_curve[train_curve["calls"] <= budget + 1e-9]
    if ok.empty:
        return int(train_curve["calls"].idxmin())
    best = ok["calls"].max()
    cand = ok[np.isclose(ok["calls"], best)]
    return int(cand["accuracy"].idxmax())


def _pick_accuracy(train_curve: pd.DataFrame, target: float) -> int:
    ok = train_curve[train_curve["accuracy"] >= target - 1e-9]
    if ok.empty:
        return int(train_curve["accuracy"].idxmax())
    return int(ok["calls"].idxmin())


def policy_scores(train: pd.DataFrame, test: pd.DataFrame, name: str, seed: int):
    """(out-of-fold scores on the policy tracks, scores on the test tracks)."""
    sc = Scorer(name, seed).fit(train)
    return sc.oof_scores(train), sc.score(test)


def run_policies(train: pd.DataFrame, test: pd.DataFrame, policies: list[str], budgets: list[float],
                 acc_ratio: float, seed: int, scores: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-track rows at calibrated thresholds, summary rows)."""
    max_t = int(max(train["T"].max(), test["T"].max()))
    test_tracks = test.loc[test["t"] == 0, "track_id"].to_numpy()
    end_acc_train = float(train.groupby("track_id")["correct_end"].first().mean())
    per_track, summary = [], []
    for name in policies:
        s_tr, s_te = scores[name] if scores and name in scores else policy_scores(train, test, name, seed)
        thr = default_thresholds(name, s_tr, max_t)
        tc = curve(train, stop_index(train, s_tr, thr), thr)
        picks = {f"B={b:g}": _pick(tc, b) for b in budgets}
        picks["match_end"] = _pick_accuracy(tc, acc_ratio * end_acc_train)
        uniq = sorted(set(picks.values()))
        st = stop_index(test, s_te, thr[uniq])
        col_of = {j: c for c, j in enumerate(uniq)}
        corr = test["correct"].to_numpy()
        tt = test["t"].to_numpy()
        TT = test["T"].to_numpy()
        for key, j in picks.items():
            idx = st[:, col_of[j]]
            per_track.append(pd.DataFrame({
                "policy": name, "operating_point": key, "track_id": test_tracks,
                "correct": corr[idx], "calls": tt[idx] + 1,
                "norm_latency": tt[idx] / np.maximum(TT[idx] - 1, 1),
            }))
            summary.append({"policy": name, "operating_point": key,
                            "threshold": float(thr[j]),
                            "train_accuracy": float(tc.loc[j, "accuracy"]),
                            "train_calls": float(tc.loc[j, "calls"]),
                            "test_accuracy": float(corr[idx].mean()),
                            "test_calls": float((tt[idx] + 1).mean())})
    o = oracle(test)
    summary.append({"policy": "oracle", "operating_point": "oracle", "threshold": np.nan,
                    "train_accuracy": np.nan, "train_calls": np.nan,
                    "test_accuracy": o["accuracy"], "test_calls": o["calls"]})
    return pd.concat(per_track, ignore_index=True), pd.DataFrame(summary)


# --------------------------------------------------------------------------------------
# pooled tables and paired cluster bootstrap
# --------------------------------------------------------------------------------------
def pooled_table(per_track: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of pooled-fold accuracy and calls."""
    g = per_track.groupby(["backbone", "policy", "operating_point", "seed"])
    t = g.agg(accuracy=("correct", "mean"), calls=("calls", "mean"),
              norm_latency=("norm_latency", "mean")).reset_index()
    out = t.groupby(["backbone", "policy", "operating_point"]).agg(
        accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        calls=("calls", "mean"), norm_latency=("norm_latency", "mean"),
        n_seeds=("seed", "nunique")).reset_index()
    out["accuracy"] *= 100
    out["accuracy_sd"] *= 100
    return out


def auc_budget(per_track: pd.DataFrame, curve_points: list[str]) -> pd.DataFrame:
    """Mean accuracy over the dense budget grid (area under the calibrated curve)."""
    sub = per_track[per_track["operating_point"].isin(curve_points)]
    per = sub.groupby(["backbone", "policy", "seed", "track_id"])["correct"].mean().reset_index()
    t = per.groupby(["backbone", "policy", "seed"])["correct"].mean().reset_index()
    return (t.groupby(["backbone", "policy"])["correct"].agg(["mean", "std"]) * 100).reset_index() \
        .rename(columns={"mean": "auc_b", "std": "auc_b_sd"})


def paired_bootstrap(per_track: pd.DataFrame, groups: pd.Series, a: str, b: str, point: str,
                     metric: str = "correct", n_boot: int = 2000, seed: int = 17) -> dict:
    """Difference a - b (pp for accuracy) with clusters = group_id, seeds averaged per draw."""
    sub = per_track[(per_track["operating_point"] == point) & per_track["policy"].isin([a, b])]
    piv = sub.pivot_table(index=["track_id"], columns=["policy", "seed"], values=metric)
    if a not in piv.columns.get_level_values(0) or b not in piv.columns.get_level_values(0):
        return {}
    diff = (piv[a] - piv[b]).mean(axis=1)                  # mean over seeds, per track
    g = groups.reindex(diff.index).fillna("?").to_numpy()
    uniq, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=diff.to_numpy())
    cnts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / cnts[draws].sum(1)
    est = float(diff.mean())
    scale = 100.0 if metric == "correct" else 1.0
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"a": a, "b": b, "operating_point": point, "metric": metric,
            "diff": est * scale, "ci_low": float(np.percentile(boot, 2.5)) * scale,
            "ci_high": float(np.percentile(boot, 97.5)) * scale, "p_boot": float(min(1.0, p)),
            "n_tracks": int(len(diff)), "n_clusters": int(len(uniq))}


def auc_bootstrap(per_track: pd.DataFrame, groups: pd.Series, a: str, b: str, curve_points: list[str],
                  n_boot: int = 2000, seed: int = 17) -> dict:
    sub = per_track[per_track["operating_point"].isin(curve_points)].copy()
    sub = sub.groupby(["policy", "seed", "track_id"])["correct"].mean().reset_index()
    sub["operating_point"] = "auc"
    return paired_bootstrap(sub, groups, a, b, "auc", "correct", n_boot, seed)
