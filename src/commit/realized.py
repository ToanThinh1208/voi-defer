"""Realized-cost evaluation (primary endpoint) and online budget pacing.

Why: thresholds calibrated on the policy tracks do not transfer their *cost* to the test
fold (LISA Light: up to 2x the nominal budget). Comparing policies at nominal budgets then
rewards the policy that overspends. Here every policy is swept over the same quantile
grid of its own out-of-fold calibration scores; the test fold yields a curve of
(realized mean calls, accuracy). Policies are compared on that curve.

Store layout: store[(backbone, seed, fold, policy)] = dict(
    tids, grp, corr[N, Q] int8, calls[N, Q] int16, calls_tr[Q], endc[N])
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .policies import Scorer, stop_index

N_Q = 201
GRID_MAX = 8.0


def sweep(train: pd.DataFrame, test: pd.DataFrame, name: str, seed: int, scores=None) -> dict:
    if scores is None:
        sc = Scorer(name, seed).fit(train)
        scores = (sc.oof_scores(train), sc.score(test))
    s_tr, s_te = scores
    if name in ("fixed", "stable"):
        thr = np.arange(0, int(max(train["T"].max(), test["T"].max())) + 1, dtype=float)
    else:
        thr = np.r_[-np.inf, np.quantile(s_tr, np.linspace(0, 1, N_Q)), np.inf]
    idx = stop_index(test, s_te, thr)
    idx_tr = stop_index(train, s_tr, thr)
    first = test["t"].to_numpy() == 0
    return {
        "tids": test.loc[first, "track_id"].to_numpy(),
        "grp": test.loc[first, "group_id"].astype(str).to_numpy(),
        "corr": test["correct"].to_numpy()[idx].astype(np.int8),
        "calls": (test["t"].to_numpy()[idx] + 1).astype(np.int16),
        "calls_tr": (train["t"].to_numpy()[idx_tr] + 1).mean(0),
        "endc": test.loc[first, "correct_end"].to_numpy().astype(np.int8),
    }


# --------------------------------------------------------------------------------------
def _runs(store, bb, pol):
    return sorted({(s, f) for (b, s, f, p) in store if b == bb and p == pol})


def _seeds(store, bb, pol):
    return sorted({s for s, _ in _runs(store, bb, pol)})


def _pooled(store, bb, pol, s):
    parts = [store[(bb, s, f, pol)] for f in range(3) if (bb, s, f, pol) in store]
    order = np.argsort(np.concatenate([p["tids"] for p in parts]))
    cat = lambda k: np.concatenate([p[k] for p in parts])[order]  # noqa: E731
    return cat("tids"), cat("grp"), cat("corr").astype(np.float64), cat("calls").astype(np.float64), cat("endc")


def _envelope(c, a):
    o = np.argsort(c, kind="stable")
    return c[o], np.maximum.accumulate(a[o])


def curve(store, bb, pol):
    cs, as_ = [], []
    for s in _seeds(store, bb, pol):
        _, _, corr, calls, _ = _pooled(store, bb, pol, s)
        cs.append(calls.mean(0))
        as_.append(corr.mean(0))
    return np.mean(cs, 0), 100 * np.mean(as_, 0)


def end_accuracy(store, bb):
    pol = next(p for (b, _, _, p) in store if b == bb)
    return 100 * np.mean([_pooled(store, bb, pol, s)[4].mean() for s in _seeds(store, bb, pol)])


def rc_auc(c, a, grid_max=GRID_MAX):
    c, a = _envelope(c, a)
    grid = np.linspace(1, grid_max, 29)
    return float(np.interp(grid, c, a).mean())


def calls_to(c, a, target):
    c, a = _envelope(c, a)
    ok = np.flatnonzero(a >= target - 1e-9)
    return float(c[ok[0]]) if len(ok) else np.nan


def static_budget(store, bb, pol, B):
    rc, ra = [], []
    for s in _seeds(store, bb, pol):
        cc = aa = n = 0
        for f in range(3):
            if (bb, s, f, pol) not in store:
                continue
            p = store[(bb, s, f, pol)]
            ok = np.flatnonzero(p["calls_tr"] <= B + 1e-9)
            j = ok[np.argmax(p["calls_tr"][ok])] if len(ok) else int(np.argmin(p["calls_tr"]))
            cc += int(p["calls"][:, j].astype(np.int64).sum())
            aa += int(p["corr"][:, j].astype(np.int64).sum())
            n += len(p["calls"])
        rc.append(cc / n)
        ra.append(100 * aa / n)
    return float(np.mean(rc)), float(np.mean(ra))


def paced_budget(store, bb, pol, B, eta=0.02, orders=3):
    """Label-free online pacing in threshold-index space: q <- q - eta (calls - B) / B."""
    rc, ra = [], []
    for s in _seeds(store, bb, pol):
        for o in range(orders):
            cc = aa = n = 0
            for f in range(3):
                if (bb, s, f, pol) not in store:
                    continue
                p = store[(bb, s, f, pol)]
                J = p["calls"].shape[1]
                ok = np.flatnonzero(p["calls_tr"] <= B + 1e-9)
                q = (ok[np.argmax(p["calls_tr"][ok])] if len(ok) else int(np.argmin(p["calls_tr"]))) / (J - 1)
                for i in np.random.default_rng(1000 * o + f).permutation(len(p["calls"])):
                    j = int(round(q * (J - 1)))
                    c = int(p["calls"][i, j])
                    cc += c
                    aa += int(p["corr"][i, j])
                    n += 1
                    q = float(np.clip(q - eta * (c - B) / B, 0.0, 1.0))
            rc.append(cc / n)
            ra.append(100 * aa / n)
    return float(np.mean(rc)), float(np.mean(ra))


def summary(store, budgets, eta=0.02) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, prow = [], []
    for bb in sorted({b for (b, _, _, _) in store}):
        E = end_accuracy(store, bb)
        for pol in sorted({p for (b, _, _, p) in store if b == bb}):
            c, a = curve(store, bb, pol)
            r = {"backbone": bb, "policy": pol, "end_acc": E, "first_acc": float(a[np.argmin(c)]),
                 "rc_auc": rc_auc(c, a), "calls_to_99": calls_to(c, a, 0.99 * E),
                 "calls_to_end": calls_to(c, a, E - 0.05)}
            sv, pv = [], []
            for B in budgets:
                sc, sa = static_budget(store, bb, pol, B)
                pc, pa = paced_budget(store, bb, pol, B, eta)
                sv.append(abs(sc - B) / B)
                pv.append(abs(pc - B) / B)
                prow.append({"backbone": bb, "policy": pol, "budget": B, "static_calls": sc, "static_acc": sa,
                             "paced_calls": pc, "paced_acc": pa})
            r["static_violation_pct"] = 100 * float(np.mean(sv))
            r["paced_violation_pct"] = 100 * float(np.mean(pv))
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(prow)


def bootstrap(store, a: tuple[str, str], b: tuple[str, str], n_boot=1000, seed=17) -> dict:
    """Paired group bootstrap of RC-AUC and calls-to-99% between (backbone, policy) pairs.

    Curves are rebuilt in every draw (resampling groups of test tracks), then compared;
    seeds are averaged inside the draw. Both arms must share the same test tracks.
    """
    seeds = sorted(set(_seeds(store, *a)) & set(_seeds(store, *b)))
    if not seeds:
        return {}
    data = {}
    for s in seeds:
        for arm in (a, b):
            tid, grp, corr, calls, endc = _pooled(store, arm[0], arm[1], s)
            data[(s, arm)] = (tid, grp, corr, calls, endc)
    tid0, grp0 = data[(seeds[0], a)][0], data[(seeds[0], a)][1]
    for s in seeds:
        if not np.array_equal(data[(s, b)][0], tid0):
            return {}
    ug, inv = np.unique(grp0, return_inverse=True)
    G = len(ug)
    cnt = np.bincount(inv, minlength=G).astype(float)

    def gsum(M):
        out = np.zeros((G,) + M.shape[1:])
        np.add.at(out, inv, M)
        return out

    sums = {k: (gsum(v[2]), gsum(v[3])) for k, v in data.items()}
    ends = {s: gsum(data[(s, a)][4].astype(float)) for s in seeds}

    def stat(w):
        n = (w * cnt).sum()
        da, dc = [], []
        for s in seeds:
            E = 100 * (w * ends[s]).sum() / n
            vals = []
            for arm in (a, b):
                sc, sl = sums[(s, arm)]
                A = 100 * (w[:, None] * sc).sum(0) / n
                C = (w[:, None] * sl).sum(0) / n
                vals.append((rc_auc(C, A), calls_to(C, A, 0.99 * E)))
            da.append(vals[0][0] - vals[1][0])
            dc.append(vals[0][1] - vals[1][1])
        return float(np.mean(da)), float(np.nanmean(dc)) if np.isfinite(dc).any() else np.nan

    est = stat(np.ones(G))
    rng = np.random.default_rng(seed)
    draws = np.array([stat(np.bincount(rng.integers(0, G, G), minlength=G).astype(float)) for _ in range(n_boot)])
    q = lambda x, p: float(np.nanpercentile(x, p)) if np.isfinite(x).any() else np.nan  # noqa: E731
    return {"a": f"{a[0]}:{a[1]}", "b": f"{b[0]}:{b[1]}", "d_rc_auc": est[0],
            "rc_ci_low": q(draws[:, 0], 2.5), "rc_ci_high": q(draws[:, 0], 97.5),
            "p_rc": float(min(1.0, 2 * min((draws[:, 0] <= 0).mean(), (draws[:, 0] >= 0).mean()))),
            "d_calls_to_99": est[1], "c99_ci_low": q(draws[:, 1], 2.5), "c99_ci_high": q(draws[:, 1], 97.5),
            "n_groups": G, "n_seeds": len(seeds)}


def figure(store, path, policies=("fixed", "confidence", "stable", "cn"), xmax=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bbs = sorted({b for (b, _, _, _) in store})
    ncol = min(4, len(bbs))
    nrow = int(np.ceil(len(bbs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.3 * nrow), squeeze=False)
    for ax in axes.flat[len(bbs):]:
        ax.axis("off")
    for ax, bb in zip(axes.flat, bbs):
        E = end_accuracy(store, bb)
        for pol in policies:
            if not _runs(store, bb, pol):
                continue
            c, a = _envelope(*curve(store, bb, pol))
            ax.plot(c, a, lw=2.0 if pol == "cn" else 1.3, ls="--" if pol == "fixed" else "-", label=pol)
        ax.axhline(0.99 * E, color="k", lw=0.7, ls=":")
        ax.set_xlim(1, xmax)
        ax.set_title(bb, fontsize=9)
        ax.set_xlabel("realized calls per track")
        ax.grid(alpha=0.3)
    for row in axes:
        row[0].set_ylabel("track accuracy (%)")
    axes.flat[len(bbs) - 1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# cost in milliseconds (calls x measured batch-1 latency of the backbone)
# --------------------------------------------------------------------------------------
def _base(bb: str) -> str:
    return bb.split("+")[0].split("/")[0]


def cost_table(summ: pd.DataFrame, cost_ms: dict) -> pd.DataFrame:
    out = summ[["backbone", "policy", "end_acc", "rc_auc", "calls_to_99"]].copy()
    out["ms_per_call"] = [cost_ms.get(_base(b), np.nan) for b in out["backbone"]]
    out["ms_to_99"] = out["calls_to_99"] * out["ms_per_call"]
    return out


def figure_ms(store, cost_ms: dict, path, policies=("fixed", "cn"), ms_max=None):
    """Accuracy vs realized milliseconds per track, every backbone on one axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bbs = sorted({b for (b, _, _, _) in store if "/mean" not in b})
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    cmap = plt.get_cmap("tab10")
    xmax = 0.0
    for i, bb in enumerate(bbs):
        ms = cost_ms.get(_base(bb))
        if ms is None or not np.isfinite(ms):
            continue
        for pol in policies:
            if not _runs(store, bb, pol):
                continue
            c, a = _envelope(*curve(store, bb, pol))
            ax.plot(c * ms, a, color=cmap(i % 10), ls="--" if pol == "fixed" else "-",
                    lw=1.1 if pol == "fixed" else 2.0, label=f"{bb} ({pol})")
            xmax = max(xmax, float(np.percentile(c * ms, 90)))
    ax.set_xscale("log")
    if ms_max:
        ax.set_xlim(right=ms_max)
    ax.set_xlabel("realized GPU time per track (ms, batch 1, log scale)")
    ax.set_ylabel("track accuracy (%)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
