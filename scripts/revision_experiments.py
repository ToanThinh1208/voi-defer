"""Revision experiments for PACE (Taimma 2027).

Subcommands:
  --build-cn : Build & cache the 4 CN realized stores (run under py11/sklearn 1.8.0)
  --step0    : Cache remaining non-learned stores & verify Table 2 reproduction <= 0.05
  --r1       : Static-Mix + PACE-Proj(0.02) bootstrap (R1 & R6)
  --r3       : Validation eta selection for all 5 online controllers (R3)
  --r2       : Shared-draw controller bootstrap for CN & Confidence (R2)
  --r4       : Exact overspend decomposition for Proj & Dual (R4)
  --r5       : Order-mode robustness: shuffle/clustered/chrono/class_clustered (R5)
  --r7       : Sign-Step median vs mean diagnostic (R7)
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "pace" / "revision" / ".mplconfig"))

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PACE_ROOT = REPO / "pace"
REV_DIR = PACE_ROOT / "revision"
CACHE_DIR = REV_DIR / "cache"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from commit import realized, run  # noqa: E402

DATASETS = {
    "lisa_sign": {
        "config": REPO / "configs" / "commit" / "lisa_sign.yaml",
        "out": PACE_ROOT / "results_lisa_sign",
    },
    "lisa_light": {
        "config": REPO / "configs" / "commit" / "lisa_light.yaml",
        "out": PACE_ROOT / "results_lisa_light (1)",
    },
    "gtsrb": {
        "config": REPO / "configs" / "commit" / "gtsrb.yaml",
        "out": PACE_ROOT / "results_gtsrb",
    },
    "openlane_v2": {
        "config": REPO / "configs" / "commit" / "openlane_v2.yaml",
        "out": PACE_ROOT / "commit_openlane_v2-20261208T114353Z-1-001" / "commit_openlane_v2",
    },
}

BACKBONES = ["convnext_tiny", "dinov2_small", "resnet50", "vit_small"]
SEEDS = [17, 29, 42]
BUDGETS = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
SCORERS_5 = ["fixed", "confidence", "margin", "stable", "cn"]
ETA = 0.02
ORDERS = 3
N_BOOT = 2000
BOOT_SEED = 17
CANDIDATE_ETAS = (0.005, 0.01, 0.02, 0.05)


def get_store(ds_name: str, scorer: str, force_rebuild: bool = False) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = CACHE_DIR / f"store_{ds_name}_{scorer}.pkl"
    if (not force_rebuild) and pkl_path.is_file():
        with open(pkl_path, "rb") as f:
            st = pickle.load(f)
        sample = next(iter(st.values()))
        if "calls_tr_mat" in sample and "grp_tr" in sample:
            return st
    t0 = time.time()
    meta = DATASETS[ds_name]
    cfg = run.load_config(str(meta["config"]))
    st = run.build_realized_store(cfg, meta["out"], BACKBONES, SEEDS, [scorer])
    with open(pkl_path, "wb") as f:
        pickle.dump(st, f, protocol=4)
    print(f"[cache] built {ds_name}/{scorer} ({len(st)} entries) in {time.time() - t0:.1f}s -> {pkl_path.name}", flush=True)
    return st


def run_build_cn() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    for ds_name in DATASETS:
        get_store(ds_name, "cn", force_rebuild=True)
    print("[build-cn] Done building all 4 CN stores.", flush=True)


def run_step0() -> pd.DataFrame:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    ref_cn = pd.read_csv(PACE_ROOT / "pace_effect_ci_all.csv")
    ref_nl = pd.read_csv(PACE_ROOT / "pace_nonlearned_ci_all.csv")
    ref = pd.concat([ref_cn, ref_nl], ignore_index=True)
    ref_ds = ref[ref["scope"] == "dataset_mean"].set_index(["dataset", "scorer"])

    rows = []
    for ds_name in DATASETS:
        for sc in SCORERS_5:
            st = get_store(ds_name, sc)
            ci_df, _ = realized.pace_effect_bootstrap(
                st, ds_name, budgets=BUDGETS, scorers=[sc],
                backbones=BACKBONES, seeds=SEEDS, eta=ETA, orders=ORDERS, n_boot=0,
            )
            r = ci_df[ci_df["scope"] == "dataset_mean"].iloc[0]
            ref_r = ref_ds.loc[(ds_name, sc)]
            es_new, ep_new = float(r["static_violation_pct"]), float(r["paced_violation_pct"])
            es_ref, ep_ref = float(ref_r["static_violation_pct"]), float(ref_r["paced_violation_pct"])
            diff_s = abs(es_new - es_ref)
            diff_p = abs(ep_new - ep_ref)
            rows.append({
                "dataset": ds_name,
                "scorer": sc,
                "E_S_new": es_new,
                "E_S_ref": es_ref,
                "diff_S": diff_s,
                "E_P_new": ep_new,
                "E_P_ref": ep_ref,
                "diff_P": diff_p,
            })
            print(f"[step0] {ds_name:<11} {sc:<10} E_S={es_new:.2f} (ref {es_ref:.2f}, d={diff_s:.4f}) | "
                  f"E_P={ep_new:.2f} (ref {ep_ref:.2f}, d={diff_p:.4f})", flush=True)
            assert diff_s <= 0.05 and diff_p <= 0.05, f"Reproduction mismatch for {ds_name}/{sc}!"

    df = pd.DataFrame(rows)
    df.to_csv(REV_DIR / "step0_repro.csv", index=False)
    print(f"[step0] ALL 20 cells matched <= 0.05 (max diff_S={df['diff_S'].max():.4f}, max diff_P={df['diff_P'].max():.4f})", flush=True)
    return df


def run_r1() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = []
    ctrls = [("static", 0.0), ("static_mix", 0.0), ("pace", ETA)]
    for ds_name in DATASETS:
        for sc in SCORERS_5:
            t_cell = time.time()
            st = get_store(ds_name, sc)
            df = realized.controller_bootstrap(
                st, ds_name, budgets=BUDGETS, scorers=[sc],
                backbones=BACKBONES, seeds=SEEDS, controllers=ctrls,
                n_boot=N_BOOT, boot_seed=BOOT_SEED, orders=ORDERS,
            )
            parts.append(df)
            ds_p = df[(df["scope"] == "dataset_mean") & (df["controller"] == "pace")].iloc[0]
            ds_m = df[(df["scope"] == "dataset_mean") & (df["controller"] == "static_mix")].iloc[0]
            ds_s = df[(df["scope"] == "dataset_mean") & (df["controller"] == "static")].iloc[0]
            print(
                f"[r1] {ds_name:<11} {sc:<10} ({time.time() - t_cell:.1f}s) | "
                f"E_S={ds_s['violation_pct']:.2f} E_M={ds_m['violation_pct']:.2f} E_P={ds_p['violation_pct']:.2f} | "
                f"dE_vs_M={ds_p['dE_vs_static_mix_est']:+.2f} [{ds_p['dE_vs_static_mix_ci_low']:+.2f},{ds_p['dE_vs_static_mix_ci_high']:+.2f}] | "
                f"iso_P={ds_p['iso_gap_pp']:+.2f}",
                flush=True,
            )

    full_df = pd.concat(parts, ignore_index=True)
    full_df.to_csv(REV_DIR / "static_mix.csv", index=False)

    # Extract R6 iso_table2.csv (20 dataset x policy cells)
    ds_rows = full_df[full_df["scope"] == "dataset_mean"].copy()
    iso_rows = []
    for ds_name in DATASETS:
        for sc in SCORERS_5:
            sub = ds_rows[(ds_rows["dataset"] == ds_name) & (ds_rows["scorer"] == sc)].set_index("controller")
            rs, rm, rp = sub.loc["static"], sub.loc["static_mix"], sub.loc["pace"]
            iso_rows.append({
                "dataset": ds_name,
                "scorer": sc,
                "n_groups": int(rp["n_groups"]),
                "E_S": float(rs["violation_pct"]),
                "E_M": float(rm["violation_pct"]),
                "E_P": float(rp["violation_pct"]),
                "dE_vs_S": float(rp["dE_vs_static_est"]),
                "dE_vs_S_ci_low": float(rp["dE_vs_static_ci_low"]),
                "dE_vs_S_ci_high": float(rp["dE_vs_static_ci_high"]),
                "dE_vs_M": float(rp["dE_vs_static_mix_est"]),
                "dE_vs_M_ci_low": float(rp["dE_vs_static_mix_ci_low"]),
                "dE_vs_M_ci_high": float(rp["dE_vs_static_mix_ci_high"]),
                "iso_S_pp": float(rs["iso_gap_pp"]),
                "iso_M_pp": float(rm["iso_gap_pp"]),
                "iso_P_pp": float(rp["iso_gap_pp"]),
                "dA_vs_S_pp": float(rp["d_acc_vs_static_est"]),
                "dA_vs_M_pp": float(rp["acc"] - rm["acc"]),
                "dC_vs_S": float(rp["d_calls_vs_static_est"]),
                "dC_vs_M": float(rp["calls"] - rm["calls"]),
            })
    iso_df = pd.DataFrame(iso_rows)
    iso_df.to_csv(REV_DIR / "iso_table2.csv", index=False)

    # Compute distinct-config win counts (backbone_mean; fixed counted once per dataset)
    bm = full_df[(full_df["scope"] == "backbone_mean") & (full_df["controller"] == "pace")].copy()
    distinct_bm = pd.concat([
        bm[bm["scorer"] != "fixed"],
        bm[(bm["scorer"] == "fixed") & (bm["backbone"] == BACKBONES[0])],
    ], ignore_index=True)
    distinct_bm["policy_type"] = np.where(distinct_bm["scorer"].isin(["fixed", "stable"]), "discrete", "continuous")

    win_rows = []
    for ds_scope, mask in [("all_4_datasets", np.ones(len(distinct_bm), dtype=bool)),
                           ("excl_lisa_sign", distinct_bm["dataset"] != "lisa_sign")]:
        sub = distinct_bm[mask]
        for cmp_name, col in [("vs_static", "dE_vs_static_est"), ("vs_static_mix", "dE_vs_static_mix_est")]:
            for ptype in ("discrete", "continuous", "total"):
                psub = sub if ptype == "total" else sub[sub["policy_type"] == ptype]
                wins = int((psub[col] > 0).sum())
                tot = int(len(psub))
                win_rows.append({
                    "dataset_scope": ds_scope,
                    "comparator": cmp_name,
                    "policy_type": ptype,
                    "wins": wins,
                    "total": tot,
                })
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(REV_DIR / "win_counts.csv", index=False)
    print("\n=== R1 Win Counts ===", flush=True)
    print(win_df.to_string(index=False), flush=True)
    print(f"[r1] Finished in {time.time() - t0:.1f}s", flush=True)


def run_r3() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = []
    for ds_name in DATASETS:
        for sc in ("cn", "confidence"):
            st = get_store(ds_name, sc)
            for ctrl in ("pace", "sign", "window20", "pi", "dual_unclipped"):
                df = realized.select_eta_on_validation(
                    st, ds_name, budgets=BUDGETS, scorers=[sc],
                    backbones=BACKBONES, seeds=SEEDS,
                    candidate_etas=CANDIDATE_ETAS, controller=ctrl, orders=ORDERS,
                )
                parts.append(df)
                g_row = df[(df["scope"] == "dataset_mean") & (df["selection_mode"] == "global")].iloc[0]
                print(
                    f"[r3] {ds_name:<11} {sc:<10} {ctrl:<14} global eta*={g_row['selected_eta']:.3f} | "
                    f"test E={g_row['test_violation_pct']:.2f}% (eta=0.02: {g_row['fixed02_violation_pct']:.2f}%)",
                    flush=True,
                )
    out_df = pd.concat(parts, ignore_index=True)
    out_df.to_csv(REV_DIR / "val_eta_all.csv", index=False)
    print(f"[r3] Finished in {time.time() - t0:.1f}s", flush=True)


def run_r2() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    val_path = REV_DIR / "val_eta_all.csv"
    if not val_path.is_file():
        raise FileNotFoundError("Run --r3 first to generate pace/revision/val_eta_all.csv")
    val_df = pd.read_csv(val_path)
    g_val = val_df[(val_df["scope"] == "dataset_mean") & (val_df["selection_mode"] == "global")].set_index(
        ["dataset", "scorer", "controller"]
    )

    base_ctrls = [
        ("static", 0.0),
        ("static_mix", 0.0),
        ("pace", 0.005),
        ("pace", 0.01),
        ("pace", 0.02),
        ("pace", 0.05),
        ("sign", 0.02),
        ("window20", 0.02),
        ("pi", 0.02),
        ("dual_unclipped", 0.02),
    ]
    online_names = ("pace", "sign", "window20", "pi", "dual_unclipped")

    # Timing probe on gtsrb/cn (largest non-openlane or big representative; probe 100 draws)
    t_probe = time.time()
    st_probe = get_store("gtsrb", "cn")
    probe_ctrls = list(dict.fromkeys(
        base_ctrls + [(c, round(float(g_val.loc[("gtsrb", "cn", c), "selected_eta"]), 6)) for c in online_names]
    ))
    realized.controller_bootstrap(
        st_probe, "gtsrb", budgets=BUDGETS, scorers=["cn"],
        backbones=BACKBONES, seeds=SEEDS, controllers=probe_ctrls,
        n_boot=100, boot_seed=BOOT_SEED, orders=ORDERS,
    )
    dt_100 = time.time() - t_probe
    # OpenLane-V2 has ~2.2x tracks of GTSRB, LISA Light ~0.52x, LISA Sign ~0.18x => total factor ~ 2*(1 + 2.2 + 0.52 + 0.18) = 7.8x
    est_2000_s = dt_100 * 20.0 * 7.8
    n_boot_eff = 2000 if est_2000_s <= 5400.0 else 1000
    print(f"[r2] 100-draw gtsrb/cn probe took {dt_100:.1f}s -> est 2000-draw total ~{est_2000_s/60:.1f} min -> using n_boot={n_boot_eff}", flush=True)

    t0 = time.time()
    for sc in ("cn", "confidence"):
        parts = []
        for ds_name in DATASETS:
            t_ds = time.time()
            st = get_store(ds_name, sc)
            val_etas = {c: round(float(g_val.loc[(ds_name, sc, c), "selected_eta"]), 6) for c in online_names}
            ctrls = list(dict.fromkeys(base_ctrls + [(c, val_etas[c]) for c in online_names]))
            df = realized.controller_bootstrap(
                st, ds_name, budgets=BUDGETS, scorers=[sc],
                backbones=BACKBONES, seeds=SEEDS, controllers=ctrls,
                n_boot=n_boot_eff, boot_seed=BOOT_SEED, orders=ORDERS,
            )
            # Tag canonical rows and append explicit val_eta* alias rows so Table 4 has every row explicitly
            df["row_kind"] = "fixed_grid"
            alias_parts = []
            for c in online_names:
                sub = df[(df["controller"] == c) & (np.isclose(df["eta"], val_etas[c]))].copy()
                sub["row_kind"] = "val_eta"
                alias_parts.append(sub)
            out_ds = pd.concat([df] + alias_parts, ignore_index=True)
            parts.append(out_ds)
            ds_m = out_ds[out_ds["scope"] == "dataset_mean"]
            p02 = ds_m[(ds_m["controller"] == "pace") & (ds_m["row_kind"] == "fixed_grid") & (np.isclose(ds_m["eta"], 0.02))].iloc[0]
            du = ds_m[(ds_m["controller"] == "dual_unclipped") & (ds_m["row_kind"] == "val_eta")].iloc[0]
            print(
                f"[r2] {ds_name:<11} {sc:<10} ({time.time() - t_ds:.1f}s) | "
                f"pace(0.02)={p02['violation_pct']:.2f}% | dual(val={du['eta']:.3f})={du['violation_pct']:.2f}%",
                flush=True,
            )
        sc_df = pd.concat(parts, ignore_index=True)
        sc_df.to_csv(REV_DIR / f"controller_ci_{sc}.csv", index=False)
    print(f"[r2] Finished in {time.time() - t0:.1f}s", flush=True)


def run_patch_r2() -> None:
    """Clean 1e-17 float-noise duplicate eta rows in controller_ci_{cn,confidence}.csv and re-run only noisy entries."""
    val_df = pd.read_csv(REV_DIR / "val_eta_all.csv")
    g_val = val_df[(val_df["scope"] == "dataset_mean") & (val_df["selection_mode"] == "global")].set_index(
        ["dataset", "scorer", "controller"]
    )
    online_names = ("pace", "sign", "window20", "pi", "dual_unclipped")
    base_exact = {0.0, 0.005, 0.01, 0.02, 0.05}

    for sc in ("cn", "confidence"):
        csv_path = REV_DIR / f"controller_ci_{sc}.csv"
        df = pd.read_csv(csv_path)
        # Drop any noisy-eta rows whose rounded eta exists as an exact-eta row in the same (dataset, controller, row_kind)
        df["eta_round"] = df["eta"].round(6)
        exact_mask = df["eta"].isin(base_exact)
        exact_keys = set(
            zip(df.loc[exact_mask, "dataset"], df.loc[exact_mask, "controller"], df.loc[exact_mask, "row_kind"], df.loc[exact_mask, "eta_round"])
        )
        drop_mask = (~exact_mask) & df.apply(
            lambda r: (r["dataset"], r["controller"], r["row_kind"], r["eta_round"]) in exact_keys, axis=1
        )
        df = df[~drop_mask].copy()

        # Check remaining val_eta rows against val_eta_all.csv
        ds_val = df[(df["scope"] == "dataset_mean") & (df["row_kind"] == "val_eta")]
        to_rerun: dict[str, list[tuple[str, float]]] = {}
        for r in ds_val.itertuples():
            vr = g_val.loc[(r.dataset, sc, r.controller)]
            exact_eta = round(float(vr["selected_eta"]), 6)
            diff = abs(float(r.violation_pct) - float(vr["test_violation_pct"]))
            if abs(float(r.eta) - exact_eta) > 1e-12 or diff > 1e-6:
                to_rerun.setdefault(r.dataset, []).append((r.controller, exact_eta))

        for ds_name, ctrls_needed in to_rerun.items():
            st = get_store(ds_name, sc)
            run_ctrls = list(dict.fromkeys([("static", 0.0), ("static_mix", 0.0), ("pace", 0.02)] + ctrls_needed))
            print(f"[patch-r2] re-running {ds_name}/{sc} for {ctrls_needed}", flush=True)
            new_df = realized.controller_bootstrap(
                st, ds_name, budgets=BUDGETS, scorers=[sc],
                backbones=BACKBONES, seeds=SEEDS, controllers=run_ctrls,
                n_boot=N_BOOT, boot_seed=BOOT_SEED, orders=ORDERS,
            )
            for ctrl, exact_eta in ctrls_needed:
                # Drop old rows for (ds_name, ctrl) with noisy eta_round == exact_eta
                df = df[~((df["dataset"] == ds_name) & (df["controller"] == ctrl) & (np.isclose(df["eta_round"], exact_eta)))].copy()
                sub = new_df[(new_df["controller"] == ctrl) & (np.isclose(new_df["eta"], exact_eta))].copy()
                sub["eta_round"] = exact_eta
                sub_fg = sub.copy()
                sub_fg["row_kind"] = "fixed_grid"
                sub_ve = sub.copy()
                sub_ve["row_kind"] = "val_eta"
                df = pd.concat([df, sub_fg, sub_ve], ignore_index=True)

        df = df.drop(columns=["eta_round"])
        # Final verification: 1 row per (dataset, controller, row_kind='val_eta') and exact match to val_eta_all.csv
        chk = df[(df["scope"] == "dataset_mean") & (df["row_kind"] == "val_eta")]
        assert len(chk) == len(DATASETS) * len(online_names), f"Expected 20 val_eta dataset_mean rows, got {len(chk)}"
        for r in chk.itertuples():
            vr = g_val.loc[(r.dataset, sc, r.controller)]
            assert abs(float(r.violation_pct) - float(vr["test_violation_pct"])) < 1e-6, (
                f"Mismatch after patch: {r.dataset}/{sc}/{r.controller}: {r.violation_pct} vs {vr['test_violation_pct']}"
            )
        df.to_csv(csv_path, index=False)
        print(f"[patch-r2] Verified and saved {csv_path.name} ({len(df)} rows)", flush=True)


def run_r4() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    parts = []
    for ds_name in DATASETS:
        for sc in ("cn", "confidence"):
            st = get_store(ds_name, sc)
            for ctrl in ("pace", "dual_unclipped"):
                df = realized.measure_overspend_decomposition(
                    st, ds_name, budgets=BUDGETS, scorers=[sc],
                    backbones=BACKBONES, seeds=SEEDS, eta=ETA, orders=ORDERS, controller=ctrl,
                )
                assert (df["max_identity_err"] < 1e-9).all(), f"Identity error >= 1e-9 for {ds_name}/{sc}/{ctrl}"
                parts.append(df)
    out_df = pd.concat(parts, ignore_index=True)
    out_df.to_csv(REV_DIR / "overspend_decomp.csv", index=False)
    print(f"[r4] Saved overspend_decomp.csv ({len(out_df)} rows, max_id_err={out_df['max_identity_err'].max():.2e}) in {time.time() - t0:.1f}s", flush=True)


def run_r5() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gtsrb_splits = pd.read_csv(DATASETS["gtsrb"]["out"] / "splits.csv")
    gtsrb_class_map = dict(zip(gtsrb_splits["track_id"], gtsrb_splits["class_id"]))
    ctrls = [("static", 0.0), ("static_mix", 0.0), ("pace", ETA), ("dual_unclipped", ETA)]

    parts = []
    for ds_name in DATASETS:
        modes = ["shuffle", "clustered", "chrono"] + (["class_clustered"] if ds_name == "gtsrb" else [])
        cmap = gtsrb_class_map if ds_name == "gtsrb" else None
        for sc in ("cn", "confidence"):
            st = get_store(ds_name, sc)
            for omode in modes:
                df = realized.evaluate_online_controllers(
                    st, ds_name, budgets=BUDGETS, scorers=[sc],
                    backbones=BACKBONES, seeds=SEEDS, controllers=ctrls,
                    orders=ORDERS, order_mode=omode, class_map=cmap,
                )
                df["order_mode"] = omode
                parts.append(df)
                ds_m = df[df["scope"] == "dataset_mean"].set_index("controller")
                print(
                    f"[r5] {ds_name:<11} {sc:<10} {omode:<15} | "
                    f"S={ds_m.loc['static','violation_pct']:.2f} M={ds_m.loc['static_mix','violation_pct']:.2f} "
                    f"P={ds_m.loc['pace','violation_pct']:.2f} D={ds_m.loc['dual_unclipped','violation_pct']:.2f}",
                    flush=True,
                )
    out_df = pd.concat(parts, ignore_index=True)
    out_df.to_csv(REV_DIR / "order_robustness.csv", index=False)
    print(f"[r5] Finished in {time.time() - t0:.1f}s", flush=True)


def run_r7() -> None:
    REV_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for ds_name in DATASETS:
        for sc in ("cn", "confidence"):
            st = get_store(ds_name, sc)
            folds, fold_meta = realized.validate_group_fold_disjoint(st, BACKBONES, SEEDS, [sc])
            perm_cache = {
                (o, f): realized.make_order(fold_meta[f][0], fold_meta[f][1], f, o, mode="shuffle")
                for o in range(ORDERS)
                for f in folds
            }
            for bb in BACKBONES:
                for B in BUDGETS:
                    all_calls = []
                    for s in SEEDS:
                        for o in range(ORDERS):
                            for f in folds:
                                p = st[(bb, s, f, sc)]
                                calls = p["calls"]
                                scale = calls.shape[1] - 1
                                j0 = realized.initial_threshold_index(p["calls_tr"], B)
                                q = (j0 / scale) if scale > 0 else 0.0
                                for i in perm_cache[(o, f)]:
                                    j = int(round(q * scale))
                                    c = int(calls[i, j])
                                    all_calls.append(c)
                                    step = 1.0 if c > B else (-1.0 if c < B else 0.0)
                                    q = q - ETA * step
                                    q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
                    arr = np.asarray(all_calls, dtype=np.float64)
                    med = float(np.median(arr))
                    mean_c = float(np.mean(arr))
                    rows.append({
                        "dataset": ds_name,
                        "scorer": sc,
                        "backbone": bb,
                        "budget": float(B),
                        "mean_calls": mean_c,
                        "median_calls": med,
                        "p75_calls": float(np.percentile(arr, 75)),
                        "p90_calls": float(np.percentile(arr, 90)),
                        "abs_median_err": abs(med - B),
                        "abs_mean_err": abs(mean_c - B),
                        "within_0p5": abs(med - B) <= 0.5,
                        "within_1p0": abs(med - B) <= 1.0,
                        "violation_pct": 100.0 * abs(mean_c - B) / B,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(REV_DIR / "sign_step_diag.csv", index=False)
    print(f"[r7] Total configs={len(df)} | |median-B|<=0.5: {df['within_0p5'].sum()}/{len(df)} ({100*df['within_0p5'].mean():.1f}%) | "
          f"|median-B|<=1.0: {df['within_1p0'].sum()}/{len(df)} ({100*df['within_1p0'].mean():.1f}%)", flush=True)
    print(df.groupby(["dataset", "scorer"])[["mean_calls", "median_calls", "abs_median_err", "within_0p5", "violation_pct"]].mean().to_string(), flush=True)
    print(f"[r7] Finished in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cn", action="store_true")
    ap.add_argument("--step0", action="store_true")
    ap.add_argument("--r1", action="store_true")
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--r2", action="store_true")
    ap.add_argument("--patch-r2", action="store_true")
    ap.add_argument("--r4", action="store_true")
    ap.add_argument("--r5", action="store_true")
    ap.add_argument("--r7", action="store_true")
    args = ap.parse_args()
    if args.build_cn:
        run_build_cn()
    if args.step0:
        run_step0()
    if args.r1:
        run_r1()
    if args.r3:
        run_r3()
    if args.r2:
        run_r2()
    if args.patch_r2:
        run_patch_r2()
    if args.r4:
        run_r4()
    if args.r5:
        run_r5()
    if args.r7:
        run_r7()


if __name__ == "__main__":
    main()
