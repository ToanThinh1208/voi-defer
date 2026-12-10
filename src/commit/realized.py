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
    first_tr = train["t"].to_numpy() == 0
    calls_tr_mat = (train["t"].to_numpy()[idx_tr] + 1).astype(np.int16)
    return {
        "tids": test.loc[first, "track_id"].to_numpy(),
        "grp": test.loc[first, "group_id"].astype(str).to_numpy(),
        "corr": test["correct"].to_numpy()[idx].astype(np.int8),
        "calls": (test["t"].to_numpy()[idx] + 1).astype(np.int16),
        "calls_tr": calls_tr_mat.mean(0),
        "calls_tr_mat": calls_tr_mat,
        "grp_tr": train.loc[first_tr, "group_id"].astype(str).to_numpy(),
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


def initial_threshold_index(calls_tr: np.ndarray, B: float) -> int:
    """Return the calibrated threshold column index for nominal budget ``B``."""
    ok = np.flatnonzero(calls_tr <= B + 1e-9)
    return int(ok[np.argmax(calls_tr[ok])]) if len(ok) else int(np.argmin(calls_tr))


def static_mix_params(calls_tr: np.ndarray, B: float) -> tuple[int, int, float]:
    """Return ``(j_lo, j_hi, p)`` for feedback-free mixture of neighboring thresholds."""
    j_lo = initial_threshold_index(calls_tr, B)
    if float(calls_tr[j_lo]) > B + 1e-9:
        return j_lo, j_lo, 0.0
    above = np.flatnonzero(calls_tr > B + 1e-9)
    if len(above) == 0:
        return j_lo, j_lo, 0.0
    j_hi = int(above[np.argmin(calls_tr[above])])
    c_lo = float(calls_tr[j_lo])
    c_hi = float(calls_tr[j_hi])
    if c_hi <= c_lo + 1e-12:
        return j_lo, j_lo, 0.0
    p = float(np.clip((B - c_lo) / (c_hi - c_lo), 0.0, 1.0))
    return j_lo, j_hi, p


def static_mix_matrices(entry: dict, B: float) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Return expected per-track ``(calls, corr, p, j_lo, j_hi)`` for Static-Mix at budget ``B``."""
    j_lo, j_hi, p = static_mix_params(entry["calls_tr"], B)
    calls = entry["calls"]
    corr = entry["corr"]
    mix_calls = (1.0 - p) * calls[:, j_lo].astype(np.float64) + p * calls[:, j_hi].astype(np.float64)
    mix_corr = (1.0 - p) * corr[:, j_lo].astype(np.float64) + p * corr[:, j_hi].astype(np.float64)
    return mix_calls, mix_corr, p, j_lo, j_hi


def make_order(
    tids: np.ndarray,
    grp: np.ndarray,
    f: int,
    o: int,
    mode: str = "shuffle",
    class_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Build deterministic fold replay track index ordering for ``mode``."""
    n = len(tids)
    rng = np.random.default_rng(1000 * int(o) + int(f))
    if mode == "shuffle":
        return rng.permutation(n).astype(np.int64)
    if mode == "clustered":
        ug = np.unique(grp)
        g_perm = ug[rng.permutation(len(ug))]
        parts = []
        for g in g_perm:
            idx = np.flatnonzero(grp == g)
            sub_ord = np.argsort(tids[idx], kind="stable")
            parts.append(idx[sub_ord])
        return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)
    if mode == "chrono":
        ug = np.unique(grp)
        parts = []
        for g in ug:
            idx = np.flatnonzero(grp == g)
            sub_ord = np.argsort(tids[idx], kind="stable")
            parts.append(idx[sub_ord])
        return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)
    if mode == "class_clustered":
        if class_ids is None:
            raise ValueError("class_ids is required for order mode 'class_clustered'")
        uc = np.unique(class_ids)
        c_perm = uc[rng.permutation(len(uc))]
        parts = []
        for c_val in c_perm:
            idx = np.flatnonzero(class_ids == c_val)
            parts.append(idx[rng.permutation(len(idx))])
        return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)
    raise ValueError(f"Unsupported order mode: {mode}")


def replay_fold(entry: dict, B: float, eta: float, track_order: np.ndarray) -> dict:
    """Replay Static (at initial threshold) and online PACE along ``track_order`` for one fold."""
    calls = entry["calls"]
    corr = entry["corr"]
    order = np.asarray(track_order, dtype=np.int64)
    J = calls.shape[1]
    scale = J - 1
    j0 = initial_threshold_index(entry["calls_tr"], B)
    static_calls = calls[order, j0].astype(np.int16, copy=True)
    static_correct = corr[order, j0].astype(np.int8, copy=True)
    L = len(order)
    paced_calls = np.empty(L, dtype=np.int16)
    paced_correct = np.empty(L, dtype=np.int8)
    q = (j0 / scale) if scale > 0 else 0.0
    for pos, i in enumerate(order):
        j = int(round(q * scale))
        c = int(calls[i, j])
        paced_calls[pos] = c
        paced_correct[pos] = int(corr[i, j])
        q = q - eta * (c - B) / B
        if q < 0.0:
            q = 0.0
        elif q > 1.0:
            q = 1.0
    return {
        "j0": j0,
        "static_calls": static_calls,
        "static_correct": static_correct,
        "paced_calls": paced_calls,
        "paced_correct": paced_correct,
    }


def _folds(store, bb, s, pol):
    return sorted({f for (b, sd, f, p) in store if b == bb and sd == s and p == pol})


def static_budget(store, bb, pol, B):
    rc, ra = [], []
    for s in _seeds(store, bb, pol):
        cc = aa = n = 0
        for f in _folds(store, bb, s, pol):
            p = store[(bb, s, f, pol)]
            j = initial_threshold_index(p["calls_tr"], B)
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
        folds = _folds(store, bb, s, pol)
        for o in range(orders):
            cc = aa = n = 0
            for f in folds:
                p = store[(bb, s, f, pol)]
                order = np.random.default_rng(1000 * o + f).permutation(len(p["calls"]))
                res = replay_fold(p, B, eta, order)
                cc += int(res["paced_calls"].astype(np.int64).sum())
                aa += int(res["paced_correct"].astype(np.int64).sum())
                n += len(order)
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


# --------------------------------------------------------------------------------------
# Track-level PACE replay export & paired group-bootstrap CIs (with online re-replay)
# --------------------------------------------------------------------------------------
def _default_axes(store, backbones=None, seeds=None, scorers=None):
    bbs = list(backbones) if backbones is not None else sorted({b for (b, _, _, _) in store})
    pols = list(scorers) if scorers is not None else sorted({p for (b, _, _, p) in store if b in bbs})
    sds = list(seeds) if seeds is not None else sorted({s for (b, s, _, p) in store if b in bbs and p in pols})
    return bbs, sds, pols


def validate_group_fold_disjoint(store, backbones, seeds, scorers) -> tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Verify store completeness, track alignment, and that each group_id appears in only one test fold."""
    if not backbones or not seeds or not scorers:
        raise ValueError("backbones, seeds, and scorers must all be non-empty")
    folds = sorted({f for (b, s, f, p) in store if b in backbones and s in seeds and p in scorers})
    if not folds:
        raise ValueError("No matching (backbone, seed, fold, scorer) entries found in store")

    fold_meta: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    seen_groups: set[str] = set()
    for f in folds:
        ref_tids = None
        ref_grp = None
        for bb in backbones:
            for s in seeds:
                for pol in scorers:
                    key = (bb, s, f, pol)
                    if key not in store:
                        raise ValueError(f"Missing store entry {key}")
                    entry = store[key]
                    tids = np.asarray(entry["tids"])
                    grp = np.asarray(entry["grp"]).astype(str)
                    if ref_tids is None:
                        ref_tids, ref_grp = tids, grp
                    else:
                        if not np.array_equal(tids, ref_tids):
                            raise ValueError(f"Track mismatch in fold {f} for {key}")
                        if not np.array_equal(grp, ref_grp):
                            raise ValueError(f"Group mismatch in fold {f} for {key}")
        assert ref_tids is not None and ref_grp is not None
        fold_groups = set(ref_grp.tolist())
        overlap = seen_groups & fold_groups
        if overlap:
            raise ValueError(
                f"group_id(s) appear in multiple test folds (e.g. {sorted(overlap)[:5]})"
            )
        seen_groups |= fold_groups
        fold_meta[f] = (ref_tids, ref_grp)
    return folds, fold_meta


def export_pace_replay(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    eta: float = 0.02,
    orders: int = 3,
) -> pd.DataFrame:
    """Export per-track Static vs PACE replay decisions under the original shuffle protocol."""
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_f = [float(b) for b in budgets]

    cols: dict[str, list] = {
        "dataset": [],
        "backbone": [],
        "scorer": [],
        "budget": [],
        "model_seed": [],
        "fold": [],
        "order_id": [],
        "position": [],
        "group_id": [],
        "track_id": [],
        "static_correct": [],
        "paced_correct": [],
        "static_calls": [],
        "paced_calls": [],
    }
    perm_cache = {
        (o, f): np.random.default_rng(1000 * o + f).permutation(len(fold_meta[f][0]))
        for o in range(orders)
        for f in folds
    }

    for bb in bbs:
        for pol in pols:
            for B in budgets_f:
                for s in sds:
                    for o in range(orders):
                        for f in folds:
                            p = store[(bb, s, f, pol)]
                            tids, grp = fold_meta[f]
                            order = perm_cache[(o, f)]
                            res = replay_fold(p, B, eta, order)
                            L = len(order)
                            cols["dataset"].append(np.full(L, dataset, dtype=object))
                            cols["backbone"].append(np.full(L, bb, dtype=object))
                            cols["scorer"].append(np.full(L, pol, dtype=object))
                            cols["budget"].append(np.full(L, B, dtype=np.float64))
                            cols["model_seed"].append(np.full(L, int(s), dtype=np.int32))
                            cols["fold"].append(np.full(L, int(f), dtype=np.int32))
                            cols["order_id"].append(np.full(L, int(o), dtype=np.int32))
                            cols["position"].append(np.arange(L, dtype=np.int32))
                            cols["group_id"].append(grp[order])
                            cols["track_id"].append(tids[order])
                            cols["static_correct"].append(res["static_correct"])
                            cols["paced_correct"].append(res["paced_correct"])
                            cols["static_calls"].append(res["static_calls"])
                            cols["paced_calls"].append(res["paced_calls"])

    return pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})


def _replay_fold_batch(
    calls_arr: np.ndarray,
    corr_arr: np.ndarray,
    j0_arr: np.ndarray,
    static_calls_mat: np.ndarray,
    static_corr_mat: np.ndarray,
    budgets_arr: np.ndarray,
    orders_idx: np.ndarray,
    valid_mask: np.ndarray,
    eta: float,
    controller: str = "pace",
    window_size: int = 20,
    compute_static: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized fold replay over a batch of bootstrap draws.

    Shapes:
        calls_arr:        (n_bb, n_seeds, N_fold, J)
        corr_arr:         (n_bb, n_seeds, N_fold, J)
        j0_arr:           (n_bb, n_seeds, n_budgets)
        static_calls_mat: (n_bb, n_seeds, n_budgets, N_fold)
        static_corr_mat:  (n_bb, n_seeds, n_budgets, N_fold)
        budgets_arr:      (n_budgets,)
        orders_idx:       (batch, n_orders, L_max)
        valid_mask:       (batch, L_max)

    Returns:
        st_c: (batch, n_bb, n_seeds, n_budgets)
        st_a: (batch, n_bb, n_seeds, n_budgets)
        pa_c: (batch, n_orders, n_bb, n_seeds, n_budgets)
        pa_a: (batch, n_orders, n_bb, n_seeds, n_budgets)
    """
    if controller == "dual":
        controller = "dual_unclipped"
    if controller not in ("pace", "sign", "window20", "pi", "dual_unclipped"):
        raise ValueError(f"Unsupported bootstrap controller: {controller}")
    batch, n_orders, L_max = orders_idx.shape
    n_bb, n_seeds, _, J = calls_arr.shape
    n_budgets = len(budgets_arr)
    scale = J - 1

    st_c = np.zeros((batch, n_bb, n_seeds, n_budgets), dtype=np.float64)
    st_a = np.zeros((batch, n_bb, n_seeds, n_budgets), dtype=np.float64)
    if compute_static:
        for b_i in range(batch):
            n_valid = int(valid_mask[b_i].sum())
            ti0 = orders_idx[b_i, 0, :n_valid]
            st_c[b_i] = static_calls_mat[..., ti0].sum(axis=-1)
            st_a[b_i] = static_corr_mat[..., ti0].sum(axis=-1)

    pa_c = np.zeros((batch, n_orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
    pa_a = np.zeros((batch, n_orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
    if scale > 0:
        q = np.broadcast_to(
            j0_arr[None, None, ...].astype(np.float64) / scale,
            (batch, n_orders, n_bb, n_seeds, n_budgets),
        ).copy()
    else:
        q = np.zeros((batch, n_orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
    u = q.copy() if controller in ("dual_unclipped", "pi") else None
    buf = np.zeros((batch, n_orders, n_bb, n_seeds, n_budgets, window_size), dtype=np.float64) if controller == "window20" else None
    buf_sum = np.zeros((batch, n_orders, n_bb, n_seeds, n_budgets), dtype=np.float64) if controller == "window20" else None

    bb_idx = np.arange(n_bb, dtype=np.int64)[None, None, :, None, None]
    s_idx = np.arange(n_seeds, dtype=np.int64)[None, None, None, :, None]
    budgets_5d = budgets_arr[None, None, None, None, :]

    for pos in range(L_max):
        v = valid_mask[:, pos]
        if not v.any():
            continue
        ti_5d = orders_idx[:, :, pos, None, None, None]
        j = np.rint(q * scale).astype(np.int64)
        c = calls_arr[bb_idx, s_idx, ti_5d, j]
        a = corr_arr[bb_idx, s_idx, ti_5d, j]
        v5 = v[:, None, None, None, None]
        pa_c += np.where(v5, c, 0)
        pa_a += np.where(v5, a, 0)
        if controller == "pace":
            q_next = np.clip(q - eta * (c - budgets_5d) / budgets_5d, 0.0, 1.0)
            q = np.where(v5, q_next, q)
        elif controller == "sign":
            step = np.where(c > budgets_5d, 1.0, np.where(c < budgets_5d, -1.0, 0.0))
            q_next = np.clip(q - eta * step, 0.0, 1.0)
            q = np.where(v5, q_next, q)
        elif controller == "window20":
            slot = pos % window_size
            if pos >= window_size:
                buf_sum = np.where(v5, buf_sum - buf[..., slot], buf_sum)
            buf[..., slot] = np.where(v5, c, buf[..., slot])
            buf_sum = np.where(v5, buf_sum + c, buf_sum)
            c_bar = buf_sum / float(min(pos + 1, window_size))
            q_next = np.clip(q - eta * (c_bar - budgets_5d) / budgets_5d, 0.0, 1.0)
            q = np.where(v5, q_next, q)
        elif controller == "pi":
            err = (c - budgets_5d) / budgets_5d
            u = np.where(v5, u - eta * err, u)
            q = np.where(v5, np.clip(u - eta * err, 0.0, 1.0), q)
        else:  # dual_unclipped
            u = np.where(v5, u - eta * (c - budgets_5d) / budgets_5d, u)
            q = np.where(v5, np.clip(u, 0.0, 1.0), q)

    return st_c, st_a, pa_c, pa_a


def _budget_label(b: float) -> str:
    return f"{float(b):g}"


def _compute_pace_metrics(
    st_c: np.ndarray,
    st_a: np.ndarray,
    pa_c: np.ndarray,
    pa_a: np.ndarray,
    budgets_arr: np.ndarray,
):
    """Given mean calls & acc (%) arrays of shape (..., n_budgets), return PACE comparison metrics."""
    b_shape = (1,) * (st_c.ndim - 1) + (len(budgets_arr),)
    b_view = budgets_arr.reshape(b_shape)
    e_st = 100.0 * np.abs(st_c - b_view) / b_view
    e_pa = 100.0 * np.abs(pa_c - b_view) / b_view
    return {
        "static_calls": st_c,
        "paced_calls": pa_c,
        "static_acc": st_a,
        "paced_acc": pa_a,
        "static_violation_pct": e_st,
        "paced_violation_pct": e_pa,
        "violation_reduction": e_st - e_pa,
        "acc_delta": pa_a - st_a,
        "calls_delta": pa_c - st_c,
    }


def _ci_bounds(draws: np.ndarray | None) -> tuple[float, float]:
    if draws is None or len(draws) == 0:
        return np.nan, np.nan
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def pace_effect_bootstrap(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    eta: float = 0.02,
    orders: int = 3,
    n_boot: int = 2000,
    boot_seed: int = 17,
    batch_size: int = 100,
    controller: str = "pace",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired group bootstrap CIs for Static vs PACE (re-replaying PACE on each resampled stream).

    Resamples ``group_id`` with replacement within each test fold, preserves all tracks of a
    selected group, and shares the same arrival stream across Static/PACE and all backbones,
    model seeds, scorers, and budgets in the dataset.
    """
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_arr = np.asarray([float(b) for b in budgets], dtype=np.float64)
    n_bb, n_seeds, n_budgets = len(bbs), len(sds), len(budgets_arr)
    n_tracks = sum(len(fold_meta[f][0]) for f in folds)
    n_groups = sum(len(np.unique(fold_meta[f][1])) for f in folds)

    # Pre-pack fold arrays per (pol, f) and compute exact original-stream point estimates.
    packed: dict[tuple[str, int], dict] = {}
    orig_st_c = {pol: np.zeros((n_bb, n_seeds, n_budgets), dtype=np.float64) for pol in pols}
    orig_st_a = {pol: np.zeros((n_bb, n_seeds, n_budgets), dtype=np.float64) for pol in pols}
    orig_pa_c = {pol: np.zeros((orders, n_bb, n_seeds, n_budgets), dtype=np.float64) for pol in pols}
    orig_pa_a = {pol: np.zeros((orders, n_bb, n_seeds, n_budgets), dtype=np.float64) for pol in pols}

    orig_orders = {
        f: np.stack(
            [np.random.default_rng(1000 * o + f).permutation(len(fold_meta[f][0])) for o in range(orders)],
            axis=0,
        )[None, :, :]
        for f in folds
    }
    orig_masks = {f: np.ones((1, len(fold_meta[f][0])), dtype=bool) for f in folds}

    for pol in pols:
        for f in folds:
            j_vals = {store[(bb, s, f, pol)]["calls"].shape[1] for bb in bbs for s in sds}
            if len(j_vals) != 1:
                raise ValueError(f"Inconsistent threshold grid size J for scorer={pol}, fold={f}: {j_vals}")
            J = next(iter(j_vals))
            N_f = len(fold_meta[f][0])
            calls_arr = np.empty((n_bb, n_seeds, N_f, J), dtype=np.int16)
            corr_arr = np.empty((n_bb, n_seeds, N_f, J), dtype=np.int8)
            j0_arr = np.empty((n_bb, n_seeds, n_budgets), dtype=np.int64)
            sc_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.int16)
            sa_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.int8)
            for bi, bb in enumerate(bbs):
                for si, s in enumerate(sds):
                    entry = store[(bb, s, f, pol)]
                    calls_arr[bi, si] = entry["calls"]
                    corr_arr[bi, si] = entry["corr"]
                    for ki, B in enumerate(budgets_arr):
                        j0 = initial_threshold_index(entry["calls_tr"], float(B))
                        j0_arr[bi, si, ki] = j0
                        sc_mat[bi, si, ki] = entry["calls"][:, j0]
                        sa_mat[bi, si, ki] = entry["corr"][:, j0]
            pack = {
                "calls_arr": calls_arr,
                "corr_arr": corr_arr,
                "j0_arr": j0_arr,
                "sc_mat": sc_mat,
                "sa_mat": sa_mat,
            }
            packed[(pol, f)] = pack

            fc, fa, pc, pa = _replay_fold_batch(
                calls_arr, corr_arr, j0_arr, sc_mat, sa_mat, budgets_arr, orig_orders[f], orig_masks[f], eta,
                controller=controller,
            )
            orig_st_c[pol] += fc[0]
            orig_st_a[pol] += fa[0]
            orig_pa_c[pol] += pc[0]
            orig_pa_a[pol] += pa[0]

    # Pre-index groups per fold for fast paired group resampling.
    fold_groups: dict[int, list[np.ndarray]] = {}
    for f in folds:
        _, grp = fold_meta[f]
        ug = np.unique(grp)
        fold_groups[f] = [np.flatnonzero(grp == g).astype(np.int64) for g in ug]

    boot_main: dict[str, dict[str, np.ndarray]] = {}
    boot_order: dict[str, dict[str, np.ndarray]] = {}
    if n_boot > 0:
        for pol in pols:
            boot_main[pol] = {
                k: np.empty((n_boot, n_bb, n_budgets), dtype=np.float64)
                for k in ("violation_reduction", "acc_delta", "calls_delta")
            }
            boot_order[pol] = {
                k: np.empty((n_boot, orders, n_bb, n_budgets), dtype=np.float64)
                for k in ("violation_reduction", "acc_delta", "calls_delta")
            }

        rng = np.random.default_rng(boot_seed)
        for start in range(0, n_boot, batch_size):
            bsz = min(batch_size, n_boot - start)
            batch_orders: dict[int, np.ndarray] = {}
            batch_masks: dict[int, np.ndarray] = {}
            n_tot = np.zeros(bsz, dtype=np.float64)

            for f in folds:
                g_lists = fold_groups[f]
                G_f = len(g_lists)
                raw_streams = []
                lengths = np.empty(bsz, dtype=np.int64)
                for d in range(bsz):
                    g_draw = rng.integers(0, G_f, size=G_f)
                    base_tracks = np.concatenate([g_lists[gi] for gi in g_draw])
                    L_df = len(base_tracks)
                    lengths[d] = L_df
                    n_tot[d] += L_df
                    raw_streams.append(
                        np.stack([base_tracks[rng.permutation(L_df)] for _ in range(orders)], axis=0)
                    )
                L_max = int(lengths.max())
                orders_idx = np.zeros((bsz, orders, L_max), dtype=np.int64)
                valid_mask = np.zeros((bsz, L_max), dtype=bool)
                for d in range(bsz):
                    L_df = int(lengths[d])
                    orders_idx[d, :, :L_df] = raw_streams[d]
                    valid_mask[d, :L_df] = True
                batch_orders[f] = orders_idx
                batch_masks[f] = valid_mask

            for pol in pols:
                st_c_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
                st_a_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
                pa_c_sum = np.zeros((bsz, orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
                pa_a_sum = np.zeros((bsz, orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
                for f in folds:
                    pk = packed[(pol, f)]
                    fc, fa, pc, pa = _replay_fold_batch(
                        pk["calls_arr"],
                        pk["corr_arr"],
                        pk["j0_arr"],
                        pk["sc_mat"],
                        pk["sa_mat"],
                        budgets_arr,
                        batch_orders[f],
                        batch_masks[f],
                        eta,
                        controller=controller,
                    )
                    st_c_sum += fc
                    st_a_sum += fa
                    pa_c_sum += pc
                    pa_a_sum += pa

                st_c = st_c_sum / n_tot[:, None, None, None]
                st_a = 100.0 * st_a_sum / n_tot[:, None, None, None]
                pa_c = pa_c_sum / n_tot[:, None, None, None, None]
                pa_a = 100.0 * pa_a_sum / n_tot[:, None, None, None, None]

                m_main = _compute_pace_metrics(
                    st_c.mean(axis=2),
                    st_a.mean(axis=2),
                    pa_c.mean(axis=(1, 3)),
                    pa_a.mean(axis=(1, 3)),
                    budgets_arr,
                )
                m_ord = _compute_pace_metrics(
                    np.broadcast_to(st_c.mean(axis=2)[:, None, :, :], (bsz, orders, n_bb, n_budgets)),
                    np.broadcast_to(st_a.mean(axis=2)[:, None, :, :], (bsz, orders, n_bb, n_budgets)),
                    pa_c.mean(axis=3),
                    pa_a.mean(axis=3),
                    budgets_arr,
                )
                for k in ("violation_reduction", "acc_delta", "calls_delta"):
                    boot_main[pol][k][start : start + bsz] = m_main[k]
                    boot_order[pol][k][start : start + bsz] = m_ord[k]

    def _build_rows(pol: str, est_m: dict, boot_m: dict | None, order_id: int | None = None) -> list[dict]:
        rows = []
        # config rows
        for bi, bb in enumerate(bbs):
            for ki, B in enumerate(budgets_arr):
                row = {
                    "dataset": dataset,
                    "scope": "config",
                }
                if order_id is not None:
                    row["order_id"] = order_id
                row.update({
                    "backbone": bb,
                    "scorer": pol,
                    "budget": _budget_label(B),
                    "eta": float(eta),
                    "n_tracks": int(n_tracks),
                    "n_groups": int(n_groups),
                    "n_seeds": int(n_seeds),
                    "n_orders": 1 if order_id is not None else int(orders),
                    "n_boot": int(n_boot),
                    "boot_seed": int(boot_seed),
                    "static_calls": float(est_m["static_calls"][bi, ki]),
                    "paced_calls": float(est_m["paced_calls"][bi, ki]),
                    "static_acc": float(est_m["static_acc"][bi, ki]),
                    "paced_acc": float(est_m["paced_acc"][bi, ki]),
                    "static_violation_pct": float(est_m["static_violation_pct"][bi, ki]),
                    "paced_violation_pct": float(est_m["paced_violation_pct"][bi, ki]),
                })
                for metric in ("violation_reduction", "acc_delta", "calls_delta"):
                    lo, hi = _ci_bounds(None if boot_m is None else boot_m[metric][:, bi, ki])
                    row[f"{metric}_est"] = float(est_m[metric][bi, ki])
                    row[f"{metric}_ci_low"] = lo
                    row[f"{metric}_ci_high"] = hi
                rows.append(row)

        # backbone_mean rows (averaged across budgets inside each draw)
        for bi, bb in enumerate(bbs):
            row = {
                "dataset": dataset,
                "scope": "backbone_mean",
            }
            if order_id is not None:
                row["order_id"] = order_id
            row.update({
                "backbone": bb,
                "scorer": pol,
                "budget": "ALL",
                "eta": float(eta),
                "n_tracks": int(n_tracks),
                "n_groups": int(n_groups),
                "n_seeds": int(n_seeds),
                "n_orders": 1 if order_id is not None else int(orders),
                "n_boot": int(n_boot),
                "boot_seed": int(boot_seed),
                "static_calls": float(est_m["static_calls"][bi].mean()),
                "paced_calls": float(est_m["paced_calls"][bi].mean()),
                "static_acc": float(est_m["static_acc"][bi].mean()),
                "paced_acc": float(est_m["paced_acc"][bi].mean()),
                "static_violation_pct": float(est_m["static_violation_pct"][bi].mean()),
                "paced_violation_pct": float(est_m["paced_violation_pct"][bi].mean()),
            })
            for metric in ("violation_reduction", "acc_delta", "calls_delta"):
                lo, hi = _ci_bounds(None if boot_m is None else boot_m[metric][:, bi, :].mean(axis=1))
                row[f"{metric}_est"] = float(est_m[metric][bi].mean())
                row[f"{metric}_ci_low"] = lo
                row[f"{metric}_ci_high"] = hi
            rows.append(row)

        # dataset_mean row (averaged across backbones x budgets inside each draw)
        row = {
            "dataset": dataset,
            "scope": "dataset_mean",
        }
        if order_id is not None:
            row["order_id"] = order_id
        row.update({
            "backbone": "ALL",
            "scorer": pol,
            "budget": "ALL",
            "eta": float(eta),
            "n_tracks": int(n_tracks),
            "n_groups": int(n_groups),
            "n_seeds": int(n_seeds),
            "n_orders": 1 if order_id is not None else int(orders),
            "n_boot": int(n_boot),
            "boot_seed": int(boot_seed),
            "static_calls": float(est_m["static_calls"].mean()),
            "paced_calls": float(est_m["paced_calls"].mean()),
            "static_acc": float(est_m["static_acc"].mean()),
            "paced_acc": float(est_m["paced_acc"].mean()),
            "static_violation_pct": float(est_m["static_violation_pct"].mean()),
            "paced_violation_pct": float(est_m["paced_violation_pct"].mean()),
        })
        for metric in ("violation_reduction", "acc_delta", "calls_delta"):
            lo, hi = _ci_bounds(None if boot_m is None else boot_m[metric].mean(axis=(1, 2)))
            row[f"{metric}_est"] = float(est_m[metric].mean())
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
        return rows

    ci_rows, order_rows = [], []
    for pol in pols:
        st_c_orig = orig_st_c[pol] / n_tracks
        st_a_orig = 100.0 * orig_st_a[pol] / n_tracks
        pa_c_orig = orig_pa_c[pol] / n_tracks
        pa_a_orig = 100.0 * orig_pa_a[pol] / n_tracks

        est_main = _compute_pace_metrics(
            st_c_orig.mean(axis=1),
            st_a_orig.mean(axis=1),
            pa_c_orig.mean(axis=(0, 2)),
            pa_a_orig.mean(axis=(0, 2)),
            budgets_arr,
        )
        ci_rows.extend(_build_rows(pol, est_main, boot_main.get(pol)))

        for o in range(orders):
            est_o = _compute_pace_metrics(
                st_c_orig.mean(axis=1),
                st_a_orig.mean(axis=1),
                pa_c_orig[o].mean(axis=1),
                pa_a_orig[o].mean(axis=1),
                budgets_arr,
            )
            boot_o = (
                {k: v[:, o, :, :] for k, v in boot_order[pol].items()}
                if pol in boot_order
                else None
            )
            order_rows.extend(_build_rows(pol, est_o, boot_o, order_id=o))

    return pd.DataFrame(ci_rows), pd.DataFrame(order_rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = [str(c) for c in df.columns]
        rows = [[str(v) for v in row] for row in df.itertuples(index=False, name=None)]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(r) + " |" for r in rows)
        return "\n".join(lines)


def pace_summary_markdown(
    ci_df: pd.DataFrame,
    order_ci_df: pd.DataFrame | None = None,
    repro_note: str | None = None,
) -> str:
    """Render a readable Markdown report for PACE effect CIs (showing n_groups alongside CIs)."""

    def _fmt(est, lo, hi, decimals=2):
        if np.isnan(lo) or np.isnan(hi):
            return f"{est:+.{decimals}f}"
        return f"{est:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]"

    lines = [
        "# PACE Static-vs-Online Bootstrap Summary",
        "",
        "95% paired group-bootstrap CIs are conditional on the trained backbone checkpoints, "
        "calibrated scorers, and shuffled stream replay protocol (`eta` online update per track).",
        "",
    ]
    if repro_note:
        lines.extend([repro_note, ""])

    ds_rows = ci_df[ci_df["scope"].isin(["dataset_mean", "backbone_mean"])].copy()
    if not ds_rows.empty:
        disp = pd.DataFrame({
            "dataset": ds_rows["dataset"],
            "scope": ds_rows["scope"],
            "backbone": ds_rows["backbone"],
            "scorer": ds_rows["scorer"],
            "n_tracks": ds_rows["n_tracks"],
            "n_groups": ds_rows["n_groups"],
            "E_static (%)": ds_rows["static_violation_pct"].round(2),
            "E_PACE (%)": ds_rows["paced_violation_pct"].round(2),
            "dE (E_st - E_PACE, pp)": [
                _fmt(r.violation_reduction_est, r.violation_reduction_ci_low, r.violation_reduction_ci_high)
                for r in ds_rows.itertuples()
            ],
            "dA (PACE - Static, pp)": [
                _fmt(r.acc_delta_est, r.acc_delta_ci_low, r.acc_delta_ci_high)
                for r in ds_rows.itertuples()
            ],
            "dC (PACE - Static, calls)": [
                _fmt(r.calls_delta_est, r.calls_delta_ci_low, r.calls_delta_ci_high, 3)
                for r in ds_rows.itertuples()
            ],
        })
        lines.extend(["## Dataset & Backbone Means", "", _df_to_markdown(disp), ""])

    if order_ci_df is not None and not order_ci_df.empty:
        o_ds = order_ci_df[order_ci_df["scope"] == "dataset_mean"].copy()
        if not o_ds.empty:
            odisp = pd.DataFrame({
                "dataset": o_ds["dataset"],
                "scorer": o_ds["scorer"],
                "order_id": o_ds["order_id"],
                "n_groups": o_ds["n_groups"],
                "E_PACE (%)": o_ds["paced_violation_pct"].round(2),
                "dE (pp)": [
                    _fmt(r.violation_reduction_est, r.violation_reduction_ci_low, r.violation_reduction_ci_high)
                    for r in o_ds.itertuples()
                ],
                "dA (pp)": [
                    _fmt(r.acc_delta_est, r.acc_delta_ci_low, r.acc_delta_ci_high)
                    for r in o_ds.itertuples()
                ],
                "dC (calls)": [
                    _fmt(r.calls_delta_est, r.calls_delta_ci_low, r.calls_delta_ci_high, 3)
                    for r in o_ds.itertuples()
                ],
            })
            lines.extend(["## Order-Specific Sensitivity (dataset_mean)", "", _df_to_markdown(odisp), ""])

    return "\n".join(lines)


def evaluate_online_controllers(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    controllers=None,
    orders: int = 3,
    window_size: int = 20,
    order_mode: str = "shuffle",
    class_map: dict | None = None,
) -> pd.DataFrame:
    """Evaluate alternative online threshold controllers under the specified replay order protocol.

    Supported ``controllers`` entries are ``(mode, eta)`` tuples where ``mode`` is one of
    ``'static'``, ``'static_mix'``, ``'pace'``, ``'sign'``, ``'window20'``, ``'pi'``, or ``'dual_unclipped'``.
    """
    if controllers is None:
        controllers = [
            ("static", 0.0),
            ("pace", 0.005),
            ("pace", 0.01),
            ("pace", 0.02),
            ("pace", 0.05),
            ("sign", 0.02),
            ("window20", 0.02),
            ("pi", 0.02),
            ("dual_unclipped", 0.02),
        ]
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_f = [float(b) for b in budgets]
    n_orders_eff = 1 if order_mode == "chrono" else orders
    perm_cache = {}
    for o in range(n_orders_eff):
        for f in folds:
            tids_f, grp_f = fold_meta[f]
            c_ids = None if class_map is None else np.asarray([class_map[t] for t in tids_f])
            perm_cache[(o, f)] = make_order(tids_f, grp_f, f, o, mode=order_mode, class_ids=c_ids)
    env_cache = {
        (bb, pol): _envelope(*curve(store, bb, pol))
        for pol in pols
        for bb in bbs
    }

    cfg_rows = []
    for mode, eta in controllers:
        if mode == "dual":
            mode = "dual_unclipped"
        if mode not in ("static", "static_mix", "pace", "sign", "window20", "pi", "dual_unclipped"):
            raise ValueError(f"Unsupported controller mode: {mode}")
        for pol in pols:
            for bb in bbs:
                c_env, a_env = env_cache[(bb, pol)]
                for B in budgets_f:
                    rc, ra = [], []
                    for s in sds:
                        if mode == "static":
                            cc = aa = n = 0
                            for f in folds:
                                p = store[(bb, s, f, pol)]
                                j0 = initial_threshold_index(p["calls_tr"], B)
                                cc += int(p["calls"][:, j0].astype(np.int64).sum())
                                aa += int(p["corr"][:, j0].astype(np.int64).sum())
                                n += len(p["calls"])
                            rc.append(cc / n)
                            ra.append(100.0 * aa / n)
                        elif mode == "static_mix":
                            cc = aa = 0.0
                            n = 0
                            for f in folds:
                                p = store[(bb, s, f, pol)]
                                mc_arr, ma_arr, _, _, _ = static_mix_matrices(p, B)
                                cc += float(mc_arr.sum())
                                aa += float(ma_arr.sum())
                                n += len(mc_arr)
                            rc.append(cc / n)
                            ra.append(100.0 * aa / n)
                        elif mode == "pace":
                            for o in range(n_orders_eff):
                                cc = aa = n = 0
                                for f in folds:
                                    p = store[(bb, s, f, pol)]
                                    order = perm_cache[(o, f)]
                                    res = replay_fold(p, B, float(eta), order)
                                    cc += int(res["paced_calls"].astype(np.int64).sum())
                                    aa += int(res["paced_correct"].astype(np.int64).sum())
                                    n += len(order)
                                rc.append(cc / n)
                                ra.append(100.0 * aa / n)
                        else:
                            for o in range(n_orders_eff):
                                cc = aa = n = 0
                                for f in folds:
                                    p = store[(bb, s, f, pol)]
                                    j0 = initial_threshold_index(p["calls_tr"], B)
                                    fc, fa, fn = _replay_array_calls_and_correct(
                                        p["calls"], p["corr"], j0, B, float(eta),
                                        perm_cache[(o, f)], mode, window_size=window_size,
                                    )
                                    cc += fc
                                    aa += fa
                                    n += fn
                                rc.append(cc / n)
                                ra.append(100.0 * aa / n)
                    mc = float(np.mean(rc))
                    ma = float(np.mean(ra))
                    dev = 100.0 * abs(mc - B) / B
                    iso_gap = ma - float(np.interp(mc, c_env, a_env))
                    cfg_rows.append({
                        "dataset": dataset,
                        "scope": "config",
                        "controller": mode,
                        "eta": float(eta),
                        "backbone": bb,
                        "scorer": pol,
                        "budget": B,
                        "calls": mc,
                        "acc": ma,
                        "violation_pct": dev,
                        "iso_gap_pp": iso_gap,
                    })

    cfg_df = pd.DataFrame(cfg_rows)
    ds_df = (
        cfg_df.groupby(["dataset", "controller", "eta", "scorer"], as_index=False, sort=False)
        [["calls", "acc", "violation_pct", "iso_gap_pp"]]
        .mean()
    )
    ds_df.insert(1, "scope", "dataset_mean")
    ds_df["backbone"] = "ALL"
    ds_df["budget"] = np.nan
    return pd.concat([cfg_df, ds_df[cfg_df.columns]], ignore_index=True)


def measure_boundary_clipping(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    eta: float = 0.02,
    orders: int = 3,
) -> pd.DataFrame:
    """Measure lower/upper boundary clipping rates and ``q = 0`` occupancy for PACE-Proj."""
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_f = [float(b) for b in budgets]
    perm_cache = {
        (o, f): np.random.default_rng(1000 * o + f).permutation(len(fold_meta[f][0]))
        for o in range(orders)
        for f in folds
    }

    cfg_rows = []
    for pol in pols:
        for bb in bbs:
            for B in budgets_f:
                sc_list, pc_list = [], []
                clow_list, chigh_list, at0_list = [], [], []
                q0_list, qmean_list = [], []
                for s in sds:
                    s_c = 0
                    s_n = 0
                    for f in folds:
                        p = store[(bb, s, f, pol)]
                        j0 = initial_threshold_index(p["calls_tr"], B)
                        s_c += int(p["calls"][:, j0].astype(np.int64).sum())
                        s_n += len(p["calls"])
                    sc_list.append(s_c / s_n)

                    for o in range(orders):
                        p_c = p_n = 0
                        n_low = n_high = n_at0 = 0
                        q_sum = q0_wsum = 0.0
                        for f in folds:
                            p = store[(bb, s, f, pol)]
                            calls = p["calls"]
                            scale = calls.shape[1] - 1
                            j0 = initial_threshold_index(p["calls_tr"], B)
                            q0 = (j0 / scale) if scale > 0 else 0.0
                            q = q0
                            order = perm_cache[(o, f)]
                            q0_wsum += q0 * len(order)
                            for i in order:
                                j = int(round(q * scale))
                                if q <= 1e-12:
                                    n_at0 += 1
                                q_sum += q
                                c = int(calls[i, j])
                                p_c += c
                                p_n += 1
                                q_raw = q - float(eta) * (c - B) / B
                                if q_raw < 0.0:
                                    n_low += 1
                                    q = 0.0
                                elif q_raw > 1.0:
                                    n_high += 1
                                    q = 1.0
                                else:
                                    q = q_raw
                        pc_list.append(p_c / p_n)
                        clow_list.append(100.0 * n_low / p_n)
                        chigh_list.append(100.0 * n_high / p_n)
                        at0_list.append(100.0 * n_at0 / p_n)
                        q0_list.append(q0_wsum / p_n)
                        qmean_list.append(q_sum / p_n)

                ms = float(np.mean(sc_list))
                mp = float(np.mean(pc_list))
                cfg_rows.append({
                    "dataset": dataset,
                    "scope": "config",
                    "scorer": pol,
                    "backbone": bb,
                    "budget": B,
                    "eta": float(eta),
                    "static_calls": ms,
                    "paced_calls": mp,
                    "static_violation_pct": 100.0 * abs(ms - B) / B,
                    "paced_violation_pct": 100.0 * abs(mp - B) / B,
                    "clip_low_pct": float(np.mean(clow_list)),
                    "clip_high_pct": float(np.mean(chigh_list)),
                    "at_zero_pct": float(np.mean(at0_list)),
                    "mean_q0": float(np.mean(q0_list)),
                    "mean_q": float(np.mean(qmean_list)),
                })

    cfg_df = pd.DataFrame(cfg_rows)
    agg_cols = [
        "static_calls", "paced_calls", "static_violation_pct", "paced_violation_pct",
        "clip_low_pct", "clip_high_pct", "at_zero_pct", "mean_q0", "mean_q",
    ]
    b_df = cfg_df.groupby(["dataset", "scorer", "budget", "eta"], as_index=False, sort=False)[agg_cols].mean()
    b_df.insert(1, "scope", "budget_mean")
    b_df["backbone"] = "ALL"

    ds_df = cfg_df.groupby(["dataset", "scorer", "eta"], as_index=False, sort=False)[agg_cols].mean()
    ds_df.insert(1, "scope", "dataset_mean")
    ds_df["backbone"] = "ALL"
    ds_df["budget"] = np.nan
    return pd.concat([cfg_df, b_df[cfg_df.columns], ds_df[cfg_df.columns]], ignore_index=True)


def _replay_array_calls_and_correct(
    calls: np.ndarray,
    corr: np.ndarray | None,
    j0: int,
    B: float,
    eta: float,
    order: np.ndarray,
    controller: str,
    window_size: int = 20,
) -> tuple[int, int, int]:
    """Replay one order over ``calls[N, Q]`` (and optional ``corr[N, Q]``) and return ``(sum_calls, sum_corr, n_tracks)``."""
    if controller == "dual":
        controller = "dual_unclipped"
    if controller not in ("pace", "sign", "window20", "pi", "dual_unclipped"):
        raise ValueError(f"Unsupported replay controller: {controller}")
    scale = calls.shape[1] - 1
    q = (j0 / scale) if scale > 0 else 0.0
    u = q
    buf = np.zeros(window_size, dtype=np.float64) if controller == "window20" else None
    buf_sum = 0.0
    cnt = 0
    cc = 0
    aa = 0
    eta_f = float(eta)
    for i in order:
        j = int(round(q * scale))
        c = int(calls[i, j])
        cc += c
        if corr is not None:
            aa += int(corr[i, j])
        if controller == "pace":
            q = q - eta_f * (c - B) / B
            q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
        elif controller == "sign":
            step = 1.0 if c > B else (-1.0 if c < B else 0.0)
            q = q - eta_f * step
            q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
        elif controller == "window20":
            slot = cnt % window_size
            if cnt >= window_size:
                buf_sum -= buf[slot]
            buf[slot] = c
            buf_sum += c
            cnt += 1
            c_bar = buf_sum / (window_size if cnt >= window_size else cnt)
            q = q - eta_f * (c_bar - B) / B
            q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
        elif controller == "pi":
            err = (c - B) / B
            u = u - eta_f * err
            q = u - eta_f * err
            q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
        else:  # dual_unclipped
            u = u - eta_f * (c - B) / B
            q = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return cc, aa, len(order)


def _replay_array_calls(
    calls: np.ndarray,
    j0: int,
    B: float,
    eta: float,
    order: np.ndarray,
    controller: str,
    window_size: int = 20,
) -> tuple[int, int]:
    """Replay one order over a ``calls[N, Q]`` matrix and return ``(sum_calls, n_tracks)``."""
    cc, _, n = _replay_array_calls_and_correct(calls, None, j0, B, eta, order, controller, window_size=window_size)
    return cc, n


def select_eta_on_validation(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    candidate_etas=(0.005, 0.01, 0.02, 0.05),
    controller: str = "pace",
    orders: int = 3,
    val_seed_offset: int = 2000,
    window_size: int = 20,
) -> pd.DataFrame:
    """Select ``eta`` strictly on inner group-disjoint splits of each fold's policy split, then evaluate on test."""
    if controller == "dual":
        controller = "dual_unclipped"
    if controller not in ("pace", "sign", "window20", "pi", "dual_unclipped"):
        raise ValueError(f"Unsupported controller for eta selection: {controller}")
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_f = [float(b) for b in budgets]
    etas_f = [float(e) for e in candidate_etas]
    test_perms = {
        (o, f): np.random.default_rng(1000 * o + f).permutation(len(fold_meta[f][0]))
        for o in range(orders)
        for f in folds
    }
    env_cache = {
        (bb, pol): _envelope(*curve(store, bb, pol))
        for pol in pols
        for bb in bbs
    }

    rows = []
    for pol in pols:
        val_err: dict[tuple[str, float, float], float] = {}
        val_splits_cache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for f in folds:
            ref_entry = store[(bbs[0], sds[0], f, pol)]
            if "calls_tr_mat" not in ref_entry or "grp_tr" not in ref_entry:
                raise KeyError(
                    "Store entry lacks 'calls_tr_mat'/'grp_tr'; rebuild realized store using current sweep()."
                )
            grp_tr = ref_entry["grp_tr"]
            ug_tr = np.unique(grp_tr)
            if len(ug_tr) >= 2:
                val_g0 = set(ug_tr[0::2])
                m0 = np.isin(grp_tr, list(val_g0))
                masks = [(~m0, m0), (m0, ~m0)]
            else:
                idx_all = np.arange(len(grp_tr))
                m0 = (idx_all % 2) == 0
                masks = [(~m0, m0), (m0, ~m0)]
            val_splits_cache[f] = masks

        val_perms = {
            (o, f, h): np.random.default_rng(val_seed_offset + 1000 * o + 10 * f + h).permutation(
                int(val_splits_cache[f][h][1].sum())
            )
            for o in range(orders)
            for f in folds
            for h in (0, 1)
        }

        for bb in bbs:
            for B in budgets_f:
                for eta in etas_f:
                    v_calls = []
                    for s in sds:
                        for o in range(orders):
                            vc = vn = 0
                            for f in folds:
                                p = store[(bb, s, f, pol)]
                                c_tr = p["calls_tr_mat"]
                                for h, (cal_m, val_m) in enumerate(val_splits_cache[f]):
                                    j0_in = initial_threshold_index(c_tr[cal_m].mean(0), B)
                                    c_val = c_tr[val_m]
                                    cc, n = _replay_array_calls(
                                        c_val, j0_in, B, eta, val_perms[(o, f, h)], controller, window_size=window_size
                                    )
                                    vc += cc
                                    vn += n
                            v_calls.append(vc / vn)
                    val_err[(bb, B, eta)] = 100.0 * abs(float(np.mean(v_calls)) - B) / B

        test_res: dict[tuple[str, float, float], tuple[float, float, float, float]] = {}
        static_res: dict[tuple[str, float], tuple[float, float]] = {}
        for bb in bbs:
            c_env, a_env = env_cache[(bb, pol)]
            for B in budgets_f:
                sc_list, sa_list = [], []
                for s in sds:
                    cc = aa = n = 0
                    for f in folds:
                        p = store[(bb, s, f, pol)]
                        j0 = initial_threshold_index(p["calls_tr"], B)
                        cc += int(p["calls"][:, j0].astype(np.int64).sum())
                        aa += int(p["corr"][:, j0].astype(np.int64).sum())
                        n += len(p["calls"])
                    sc_list.append(cc / n)
                    sa_list.append(100.0 * aa / n)
                ms = float(np.mean(sc_list))
                static_res[(bb, B)] = (100.0 * abs(ms - B) / B, float(np.mean(sa_list)))

                for eta in etas_f:
                    rc, ra = [], []
                    for s in sds:
                        for o in range(orders):
                            cc = aa = n = 0
                            for f in folds:
                                p = store[(bb, s, f, pol)]
                                j0 = initial_threshold_index(p["calls_tr"], B)
                                fc, fa, fn = _replay_array_calls_and_correct(
                                    p["calls"], p["corr"], j0, B, eta,
                                    test_perms[(o, f)], controller, window_size=window_size,
                                )
                                cc += fc
                                aa += fa
                                n += fn
                            rc.append(cc / n)
                            ra.append(100.0 * aa / n)
                    mc = float(np.mean(rc))
                    ma = float(np.mean(ra))
                    dev = 100.0 * abs(mc - B) / B
                    iso = ma - float(np.interp(mc, c_env, a_env))
                    test_res[(bb, B, eta)] = (mc, ma, dev, iso)

        global_eta = min(
            etas_f,
            key=lambda e: float(np.mean([val_err[(bb, B, e)] for bb in bbs for B in budgets_f])),
        )
        ref_eta = 0.02 if 0.02 in etas_f else etas_f[0]
        for sel_mode in ("per_budget", "global"):
            for bb in bbs:
                for B in budgets_f:
                    eta_star = (
                        min(etas_f, key=lambda e: val_err[(bb, B, e)])
                        if sel_mode == "per_budget"
                        else global_eta
                    )
                    tc, ta, td, tiso = test_res[(bb, B, eta_star)]
                    _, fa, fd, _ = test_res[(bb, B, ref_eta)]
                    sd, sa = static_res[(bb, B)]
                    rows.append({
                        "dataset": dataset,
                        "scope": "config",
                        "selection_mode": sel_mode,
                        "controller": controller,
                        "scorer": pol,
                        "backbone": bb,
                        "budget": B,
                        "selected_eta": eta_star,
                        "val_violation_pct": val_err[(bb, B, eta_star)],
                        "test_calls": tc,
                        "test_acc": ta,
                        "test_violation_pct": td,
                        "test_iso_gap_pp": tiso,
                        "fixed02_violation_pct": fd,
                        "fixed02_acc": fa,
                        "static_violation_pct": sd,
                        "static_acc": sa,
                    })

    cfg_df = pd.DataFrame(rows)
    agg_cols = [
        "selected_eta", "val_violation_pct", "test_calls", "test_acc",
        "test_violation_pct", "test_iso_gap_pp", "fixed02_violation_pct",
        "fixed02_acc", "static_violation_pct", "static_acc",
    ]
    ds_df = cfg_df.groupby(
        ["dataset", "selection_mode", "controller", "scorer"], as_index=False, sort=False
    )[agg_cols].mean()
    ds_df.insert(1, "scope", "dataset_mean")
    ds_df["backbone"] = "ALL"
    ds_df["budget"] = np.nan
    return pd.concat([cfg_df, ds_df[cfg_df.columns]], ignore_index=True)


def controller_bootstrap(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    controllers=None,
    n_boot: int = 2000,
    boot_seed: int = 17,
    orders: int = 3,
    batch_size: int = 100,
    window_size: int = 20,
    identity_draw: bool = False,
) -> pd.DataFrame:
    """Paired group-bootstrap across multiple online/static controllers using identical draws."""
    if controllers is None:
        controllers = [
            ("static", 0.0),
            ("static_mix", 0.0),
            ("pace", 0.02),
            ("sign", 0.02),
            ("window20", 0.02),
            ("pi", 0.02),
            ("dual_unclipped", 0.02),
        ]
    norm_ctrls: list[tuple[str, float]] = []
    for m, e in controllers:
        mm = "dual_unclipped" if m == "dual" else m
        if mm not in ("static", "static_mix", "pace", "sign", "window20", "pi", "dual_unclipped"):
            raise ValueError(f"Unsupported controller in controller_bootstrap: {m}")
        norm_ctrls.append((mm, float(e)))
    # Preserve order while deduplicating
    norm_ctrls = list(dict.fromkeys(norm_ctrls))

    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_arr = np.asarray([float(b) for b in budgets], dtype=np.float64)
    n_bb, n_seeds, n_budgets = len(bbs), len(sds), len(budgets_arr)
    n_tracks = sum(len(fold_meta[f][0]) for f in folds)
    n_groups = sum(len(np.unique(fold_meta[f][1])) for f in folds)

    env_cache = {
        (bb, pol): _envelope(*curve(store, bb, pol))
        for pol in pols
        for bb in bbs
    }
    orig_orders = {
        f: np.stack(
            [np.random.default_rng(1000 * o + f).permutation(len(fold_meta[f][0])) for o in range(orders)],
            axis=0,
        )[None, :, :]
        for f in folds
    }
    orig_masks = {f: np.ones((1, len(fold_meta[f][0])), dtype=bool) for f in folds}

    packed: dict[tuple[str, int], dict] = {}
    for pol in pols:
        for f in folds:
            j_vals = {store[(bb, s, f, pol)]["calls"].shape[1] for bb in bbs for s in sds}
            if len(j_vals) != 1:
                raise ValueError(f"Inconsistent J for scorer={pol}, fold={f}: {j_vals}")
            J = next(iter(j_vals))
            N_f = len(fold_meta[f][0])
            calls_arr = np.empty((n_bb, n_seeds, N_f, J), dtype=np.int16)
            corr_arr = np.empty((n_bb, n_seeds, N_f, J), dtype=np.int8)
            j0_arr = np.empty((n_bb, n_seeds, n_budgets), dtype=np.int64)
            sc_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.int16)
            sa_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.int8)
            mc_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.float64)
            ma_mat = np.empty((n_bb, n_seeds, n_budgets, N_f), dtype=np.float64)
            for bi, bb in enumerate(bbs):
                for si, s in enumerate(sds):
                    entry = store[(bb, s, f, pol)]
                    calls_arr[bi, si] = entry["calls"]
                    corr_arr[bi, si] = entry["corr"]
                    for ki, B in enumerate(budgets_arr):
                        j0 = initial_threshold_index(entry["calls_tr"], float(B))
                        j0_arr[bi, si, ki] = j0
                        sc_mat[bi, si, ki] = entry["calls"][:, j0]
                        sa_mat[bi, si, ki] = entry["corr"][:, j0]
                        mix_c, mix_a, _, _, _ = static_mix_matrices(entry, float(B))
                        mc_mat[bi, si, ki] = mix_c
                        ma_mat[bi, si, ki] = mix_a
            packed[(pol, f)] = {
                "calls_arr": calls_arr,
                "corr_arr": corr_arr,
                "j0_arr": j0_arr,
                "sc_mat": sc_mat,
                "sa_mat": sa_mat,
                "mc_mat": mc_mat,
                "ma_mat": ma_mat,
            }

    online_ctrls = [(m, e) for (m, e) in norm_ctrls if m not in ("static", "static_mix")]

    def _eval_batch_for_pol(pol: str, batch_orders: dict[int, np.ndarray], batch_masks: dict[int, np.ndarray],
                            n_tot: np.ndarray, bsz: int) -> dict[tuple[str, float], dict[str, np.ndarray]]:
        st_c_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
        st_a_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
        mx_c_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
        mx_a_sum = np.zeros((bsz, n_bb, n_seeds, n_budgets), dtype=np.float64)
        for f in folds:
            pk = packed[(pol, f)]
            for b_i in range(bsz):
                n_val = int(batch_masks[f][b_i].sum())
                ti0 = batch_orders[f][b_i, 0, :n_val]
                st_c_sum[b_i] += pk["sc_mat"][..., ti0].sum(axis=-1)
                st_a_sum[b_i] += pk["sa_mat"][..., ti0].sum(axis=-1)
                mx_c_sum[b_i] += pk["mc_mat"][..., ti0].sum(axis=-1)
                mx_a_sum[b_i] += pk["ma_mat"][..., ti0].sum(axis=-1)

        out: dict[tuple[str, float], dict[str, np.ndarray]] = {}
        b_view = budgets_arr.reshape((1, 1, n_budgets))
        for tag, c_sum, a_sum in (("static", st_c_sum, st_a_sum), ("static_mix", mx_c_sum, mx_a_sum)):
            c_m = (c_sum / n_tot[:, None, None, None]).mean(axis=2)
            a_m = (100.0 * a_sum / n_tot[:, None, None, None]).mean(axis=2)
            e_m = 100.0 * np.abs(c_m - b_view) / b_view
            iso_m = np.empty_like(a_m)
            for bi, bb in enumerate(bbs):
                c_env, a_env = env_cache[(bb, pol)]
                iso_m[:, bi, :] = a_m[:, bi, :] - np.interp(c_m[:, bi, :], c_env, a_env)
            out[(tag, 0.0)] = {"calls": c_m, "acc": a_m, "E": e_m, "iso": iso_m}

        for mode, eta in online_ctrls:
            pa_c_sum = np.zeros((bsz, orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
            pa_a_sum = np.zeros((bsz, orders, n_bb, n_seeds, n_budgets), dtype=np.float64)
            for f in folds:
                pk = packed[(pol, f)]
                _, _, pc, pa = _replay_fold_batch(
                    pk["calls_arr"], pk["corr_arr"], pk["j0_arr"],
                    pk["sc_mat"], pk["sa_mat"], budgets_arr,
                    batch_orders[f], batch_masks[f], eta,
                    controller=mode, window_size=window_size, compute_static=False,
                )
                pa_c_sum += pc
                pa_a_sum += pa
            c_m = (pa_c_sum / n_tot[:, None, None, None, None]).mean(axis=(1, 3))
            a_m = (100.0 * pa_a_sum / n_tot[:, None, None, None, None]).mean(axis=(1, 3))
            e_m = 100.0 * np.abs(c_m - b_view) / b_view
            iso_m = np.empty_like(a_m)
            for bi, bb in enumerate(bbs):
                c_env, a_env = env_cache[(bb, pol)]
                iso_m[:, bi, :] = a_m[:, bi, :] - np.interp(c_m[:, bi, :], c_env, a_env)
            out[(mode, eta)] = {"calls": c_m, "acc": a_m, "E": e_m, "iso": iso_m}
        return out

    # Original sample point estimates
    orig_tot = np.array([float(n_tracks)], dtype=np.float64)
    orig_res = {pol: _eval_batch_for_pol(pol, orig_orders, orig_masks, orig_tot, 1) for pol in pols}

    # Bootstrap draws (shared across all controllers and policies)
    all_keys = [("static", 0.0), ("static_mix", 0.0)] + [c for c in norm_ctrls if c not in (("static", 0.0), ("static_mix", 0.0))]
    boot_res: dict[str, dict[tuple[str, float], dict[str, np.ndarray]]] = {}
    if n_boot > 0:
        for pol in pols:
            boot_res[pol] = {
                k: {m: np.empty((n_boot, n_bb, n_budgets), dtype=np.float64) for m in ("calls", "acc", "E", "iso")}
                for k in all_keys
            }
        fold_groups = {
            f: [np.flatnonzero(fold_meta[f][1] == g).astype(np.int64) for g in np.unique(fold_meta[f][1])]
            for f in folds
        }
        rng = np.random.default_rng(boot_seed)
        for start in range(0, n_boot, batch_size):
            bsz = min(batch_size, n_boot - start)
            batch_orders: dict[int, np.ndarray] = {}
            batch_masks: dict[int, np.ndarray] = {}
            n_tot = np.zeros(bsz, dtype=np.float64)
            for f in folds:
                if identity_draw:
                    N_f = len(fold_meta[f][0])
                    batch_orders[f] = np.broadcast_to(orig_orders[f], (bsz, orders, N_f)).copy()
                    batch_masks[f] = np.ones((bsz, N_f), dtype=bool)
                    n_tot += N_f
                else:
                    g_lists = fold_groups[f]
                    G_f = len(g_lists)
                    raw_streams = []
                    lengths = np.empty(bsz, dtype=np.int64)
                    for d in range(bsz):
                        g_draw = rng.integers(0, G_f, size=G_f)
                        base_tracks = np.concatenate([g_lists[gi] for gi in g_draw])
                        L_df = len(base_tracks)
                        lengths[d] = L_df
                        n_tot[d] += L_df
                        raw_streams.append(
                            np.stack([base_tracks[rng.permutation(L_df)] for _ in range(orders)], axis=0)
                        )
                    L_max = int(lengths.max())
                    orders_idx = np.zeros((bsz, orders, L_max), dtype=np.int64)
                    valid_mask = np.zeros((bsz, L_max), dtype=bool)
                    for d in range(bsz):
                        L_df = int(lengths[d])
                        orders_idx[d, :, :L_df] = raw_streams[d]
                        valid_mask[d, :L_df] = True
                    batch_orders[f] = orders_idx
                    batch_masks[f] = valid_mask
            for pol in pols:
                bres = _eval_batch_for_pol(pol, batch_orders, batch_masks, n_tot, bsz)
                for k in all_keys:
                    for m in ("calls", "acc", "E", "iso"):
                        boot_res[pol][k][m][start : start + bsz] = bres[k][m]

    has_pace02 = ("pace", 0.02) in all_keys
    rows = []
    for pol in pols:
        o_pol = orig_res[pol]
        b_pol = boot_res.get(pol)
        for mode, eta in norm_ctrls:
            cur_o = o_pol[(mode, eta)]
            cur_b = None if b_pol is None else b_pol[(mode, eta)]
            st_o = o_pol[("static", 0.0)]
            st_b = None if b_pol is None else b_pol[("static", 0.0)]
            mx_o = o_pol[("static_mix", 0.0)]
            mx_b = None if b_pol is None else b_pol[("static_mix", 0.0)]
            p02_o = o_pol[("pace", 0.02)] if has_pace02 else None
            p02_b = (None if b_pol is None else b_pol[("pace", 0.02)]) if has_pace02 else None

            def _add_row(scope: str, bb_lbl: str, b_lbl, slc_o: tuple, slc_b_axis: tuple | None):
                def _agg_o(arr):
                    return float(arr[slc_o].mean())

                def _agg_b(arr):
                    return arr if slc_b_axis is None else arr[slc_b_axis].mean(axis=tuple(range(1, arr[slc_b_axis].ndim)))

                # Extract per-draw 1D vector across requested slice
                def _draw_vec(b_dict, key):
                    if b_dict is None:
                        return None
                    a = b_dict[key]
                    if scope == "config":
                        return a[:, slc_o[1], slc_o[2]]
                    if scope == "backbone_mean":
                        return a[:, slc_o[1], :].mean(axis=1)
                    return a.mean(axis=(1, 2))

                d_st_o = _agg_o(st_o["E"]) - _agg_o(cur_o["E"])
                d_mx_o = _agg_o(mx_o["E"]) - _agg_o(cur_o["E"])
                d_p2_o = (_agg_o(p02_o["E"]) - _agg_o(cur_o["E"])) if p02_o is not None else np.nan

                v_cur_e = _draw_vec(cur_b, "E")
                v_cur_iso = _draw_vec(cur_b, "iso")
                v_st_e = _draw_vec(st_b, "E")
                v_mx_e = _draw_vec(mx_b, "E")
                v_p2_e = _draw_vec(p02_b, "E") if p02_b is not None else None

                e_lo, e_hi = _ci_bounds(v_cur_e)
                iso_lo, iso_hi = _ci_bounds(v_cur_iso)
                dst_lo, dst_hi = _ci_bounds(None if v_st_e is None else (v_st_e - v_cur_e))
                dmx_lo, dmx_hi = _ci_bounds(None if v_mx_e is None else (v_mx_e - v_cur_e))
                dp2_lo, dp2_hi = _ci_bounds(None if v_p2_e is None else (v_p2_e - v_cur_e))

                rows.append({
                    "dataset": dataset,
                    "scope": scope,
                    "backbone": bb_lbl,
                    "scorer": pol,
                    "budget": b_lbl,
                    "controller": mode,
                    "eta": float(eta),
                    "n_tracks": int(n_tracks),
                    "n_groups": int(n_groups),
                    "n_seeds": int(n_seeds),
                    "n_orders": int(orders),
                    "n_boot": int(n_boot),
                    "boot_seed": int(boot_seed),
                    "calls": _agg_o(cur_o["calls"]),
                    "acc": _agg_o(cur_o["acc"]),
                    "violation_pct": _agg_o(cur_o["E"]),
                    "violation_ci_low": e_lo,
                    "violation_ci_high": e_hi,
                    "iso_gap_pp": _agg_o(cur_o["iso"]),
                    "iso_gap_ci_low": iso_lo,
                    "iso_gap_ci_high": iso_hi,
                    "dE_vs_static_est": d_st_o,
                    "dE_vs_static_ci_low": dst_lo,
                    "dE_vs_static_ci_high": dst_hi,
                    "dE_vs_static_mix_est": d_mx_o,
                    "dE_vs_static_mix_ci_low": dmx_lo,
                    "dE_vs_static_mix_ci_high": dmx_hi,
                    "dE_vs_pace02_est": d_p2_o,
                    "dE_vs_pace02_ci_low": dp2_lo,
                    "dE_vs_pace02_ci_high": dp2_hi,
                    "d_acc_vs_static_est": _agg_o(cur_o["acc"]) - _agg_o(st_o["acc"]),
                    "d_calls_vs_static_est": _agg_o(cur_o["calls"]) - _agg_o(st_o["calls"]),
                })

            for bi, bb in enumerate(bbs):
                for ki, B in enumerate(budgets_arr):
                    _add_row("config", bb, _budget_label(B), (0, bi, ki), None)
                _add_row("backbone_mean", bb, "ALL", (0, bi, slice(None)), None)
            _add_row("dataset_mean", "ALL", "ALL", (0, slice(None), slice(None)), None)

    return pd.DataFrame(rows)


def measure_overspend_decomposition(
    store,
    dataset: str,
    budgets,
    scorers,
    backbones=None,
    seeds=None,
    eta: float = 0.02,
    orders: int = 3,
    controller: str = "pace",
    order_mode: str = "shuffle",
    class_map: dict | None = None,
) -> pd.DataFrame:
    """Exact overspend accounting decomposition:

    mean(c) - B = B*(q0 - q_N)/(eta*N) + B*sum(d_low)/(eta*N) + B*sum(d_high)/(eta*N),
    where d_i = q_{i+1} - (q_i - eta*(c_i - B)/B) (and d_i === 0 for dual_unclipped).
    """
    if controller == "dual":
        controller = "dual_unclipped"
    if controller not in ("pace", "dual_unclipped"):
        raise ValueError(f"Unsupported controller for overspend decomposition: {controller}")
    bbs, sds, pols = _default_axes(store, backbones, seeds, scorers)
    folds, fold_meta = validate_group_fold_disjoint(store, bbs, sds, pols)
    budgets_f = [float(b) for b in budgets]
    n_orders_eff = 1 if order_mode == "chrono" else orders
    perm_cache = {}
    for o in range(n_orders_eff):
        for f in folds:
            tids_f, grp_f = fold_meta[f]
            c_ids = None if class_map is None else np.asarray([class_map[t] for t in tids_f])
            perm_cache[(o, f)] = make_order(tids_f, grp_f, f, o, mode=order_mode, class_ids=c_ids)

    cfg_rows = []
    eta_f = float(eta)
    for pol in pols:
        for bb in bbs:
            for B in budgets_f:
                sc_list, pc_list = [], []
                ov_list, bnd_list, clow_mass_list, chigh_mass_list, ctot_mass_list = [], [], [], [], []
                clow_pct_list, chigh_pct_list, at0_pct_list = [], [], []
                dq_low_events, dc_low_events = [], []
                max_id_err = 0.0
                for s in sds:
                    s_c = s_n = 0
                    for f in folds:
                        p = store[(bb, s, f, pol)]
                        j0 = initial_threshold_index(p["calls_tr"], B)
                        s_c += int(p["calls"][:, j0].astype(np.int64).sum())
                        s_n += len(p["calls"])
                    sc_list.append(s_c / s_n)

                    for o in range(n_orders_eff):
                        p_c = p_n = 0
                        n_low = n_high = n_at0 = 0
                        sum_bnd = sum_d_low = sum_d_high = 0.0
                        for f in folds:
                            p = store[(bb, s, f, pol)]
                            calls = p["calls"]
                            scale = calls.shape[1] - 1
                            j0 = initial_threshold_index(p["calls_tr"], B)
                            q0 = (j0 / scale) if scale > 0 else 0.0
                            q = q0
                            u = q0
                            order = perm_cache[(o, f)]
                            d_low_f = d_high_f = 0.0
                            for i in order:
                                j = int(round(q * scale))
                                if q <= 1e-12:
                                    n_at0 += 1
                                c = int(calls[i, j])
                                p_c += c
                                p_n += 1
                                err = (c - B) / B
                                if controller == "pace":
                                    q_raw = q - eta_f * err
                                    if q_raw < 0.0:
                                        q_next = 0.0
                                        d_i = q_next - q_raw
                                        n_low += 1
                                        d_low_f += d_i
                                        dq_low_events.append(d_i)
                                        dc_low_events.append(B * d_i / eta_f)
                                    elif q_raw > 1.0:
                                        q_next = 1.0
                                        d_i = q_next - q_raw
                                        n_high += 1
                                        d_high_f += d_i
                                    else:
                                        q_next = q_raw
                                    q = q_next
                                else:
                                    u = u - eta_f * err
                                    q = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
                            if controller == "pace":
                                sum_bnd += q0 - q
                                sum_d_low += d_low_f
                                sum_d_high += d_high_f
                            else:
                                sum_bnd += q0 - u

                        mean_c = p_c / p_n
                        overspend = mean_c - B
                        bnd_term = B * sum_bnd / (eta_f * p_n)
                        low_term = B * sum_d_low / (eta_f * p_n)
                        high_term = B * sum_d_high / (eta_f * p_n)
                        tot_clip_term = low_term + high_term
                        id_err = abs(overspend - (bnd_term + tot_clip_term))
                        if id_err > max_id_err:
                            max_id_err = id_err
                        if id_err > 1e-9:
                            raise AssertionError(
                                f"Overspend identity failed ({dataset}, {pol}, {bb}, B={B}): err={id_err}"
                            )

                        pc_list.append(mean_c)
                        ov_list.append(overspend)
                        bnd_list.append(bnd_term)
                        clow_mass_list.append(low_term)
                        chigh_mass_list.append(high_term)
                        ctot_mass_list.append(tot_clip_term)
                        clow_pct_list.append(100.0 * n_low / p_n)
                        chigh_pct_list.append(100.0 * n_high / p_n)
                        at0_pct_list.append(100.0 * n_at0 / p_n)

                ms = float(np.mean(sc_list))
                mp = float(np.mean(pc_list))
                ov_m = float(np.mean(ov_list))
                bnd_m = float(np.mean(bnd_list))
                low_m = float(np.mean(clow_mass_list))
                high_m = float(np.mean(chigh_mass_list))
                tot_m = float(np.mean(ctot_mass_list))
                cfg_rows.append({
                    "dataset": dataset,
                    "scope": "config",
                    "controller": controller,
                    "scorer": pol,
                    "backbone": bb,
                    "budget": B,
                    "eta": eta_f,
                    "static_calls": ms,
                    "online_calls": mp,
                    "static_violation_pct": 100.0 * abs(ms - B) / B,
                    "online_violation_pct": 100.0 * abs(mp - B) / B,
                    "overspend_calls": ov_m,
                    "boundary_term": bnd_m,
                    "clipped_mass_low": low_m,
                    "clipped_mass_high": high_m,
                    "clipped_mass_total": tot_m,
                    "clipped_share_abs_pct": (100.0 * abs(tot_m) / (abs(bnd_m) + abs(tot_m))) if (abs(bnd_m) + abs(tot_m)) > 1e-12 else 0.0,
                    "clipped_share_overspend_pct": (100.0 * low_m / ov_m) if ov_m > 1e-9 else np.nan,
                    "clip_low_pct": float(np.mean(clow_pct_list)),
                    "clip_high_pct": float(np.mean(chigh_pct_list)),
                    "at_zero_pct": float(np.mean(at0_pct_list)),
                    "mean_dq_per_low_clip": float(np.mean(dq_low_events)) if dq_low_events else 0.0,
                    "mean_dcalls_per_low_clip": float(np.mean(dc_low_events)) if dc_low_events else 0.0,
                    "max_identity_err": max_id_err,
                })

    cfg_df = pd.DataFrame(cfg_rows)
    agg_cols = [
        "static_calls", "online_calls", "static_violation_pct", "online_violation_pct",
        "overspend_calls", "boundary_term", "clipped_mass_low", "clipped_mass_high",
        "clipped_mass_total", "clipped_share_abs_pct", "clipped_share_overspend_pct",
        "clip_low_pct", "clip_high_pct", "at_zero_pct", "mean_dq_per_low_clip",
        "mean_dcalls_per_low_clip", "max_identity_err",
    ]
    b_df = cfg_df.groupby(["dataset", "controller", "scorer", "budget", "eta"], as_index=False, sort=False)[agg_cols].mean()
    b_df.insert(1, "scope", "budget_mean")
    b_df["backbone"] = "ALL"

    ds_df = cfg_df.groupby(["dataset", "controller", "scorer", "eta"], as_index=False, sort=False)[agg_cols].mean()
    ds_df.insert(1, "scope", "dataset_mean")
    ds_df["backbone"] = "ALL"
    ds_df["budget"] = np.nan

    for agg_df in (b_df, ds_df):
        denom = agg_df["boundary_term"].abs() + agg_df["clipped_mass_total"].abs()
        agg_df["clipped_share_abs_pct"] = np.where(denom > 1e-12, 100.0 * agg_df["clipped_mass_total"].abs() / denom, 0.0)
        agg_df["clipped_share_overspend_pct"] = np.where(
            agg_df["overspend_calls"] > 1e-9,
            100.0 * agg_df["clipped_mass_low"] / agg_df["overspend_calls"],
            np.nan,
        )
    return pd.concat([cfg_df, b_df[cfg_df.columns], ds_df[cfg_df.columns]], ignore_index=True)
