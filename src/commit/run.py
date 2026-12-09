"""Command line entry point for direction A.

    PYTHONPATH=src python -m commit.run prepare  --config configs/commit/gtsrb.yaml --data <root> --out <dir>
    PYTHONPATH=src python -m commit.run train    --config ... --out <dir> [--backbones a,b] [--seeds 17,29] \
                                                 [--shard 0 --num-shards 2] [--device cuda:0]
    PYTHONPATH=src python -m commit.run evaluate --config ... --out <dir>
    PYTHONPATH=src python -m commit.run benchmark --config ... --out <dir> --device cuda:0
    PYTHONPATH=src python -m commit.run all      --config configs/commit/synthetic.yaml --out /tmp/smoke --device cpu

Every step is resumable: finished jobs are skipped.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import cache, evaluate, models, policies, realized, sequences, splits, track_model

TRACK = "+track"


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text()) or {}
    if "inherit" in cfg:
        base = load_config(str(p.parent / cfg.pop("inherit")))
        cfg = _merge(base, cfg)
    return cfg


def _csv(s: str | None, cast=str):
    return [cast(x) for x in s.split(",")] if s else None


# --------------------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------------------
def prepare(cfg: dict, data: str, out: Path, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fp = out / "frames.parquet"
    if fp.is_file():
        frames = pd.read_parquet(fp)
    else:
        t0 = time.time()
        frames = sequences.build_frames(cfg["dataset"], Path(data), cfg)
        frames.to_parquet(fp, index=False)
        print(f"[prepare] {len(frames)} frames, {frames.track_id.nunique()} tracks "
              f"({time.time() - t0:.0f}s)")
    tracks = sequences.tracks_table(frames)
    sp = splits.assign_splits(tracks, cfg)
    sp.to_csv(out / "splits.csv", index=False)
    crop_path = cache.build_cache(frames, cfg, out, workers=workers)
    summary = {
        "dataset": cfg["dataset"], "frames": int(len(frames)), "tracks": int(len(tracks)),
        "groups": int(tracks.group_id.nunique()), "classes": int(tracks.class_id.nunique()),
        "frames_per_track": tracks.n_frames.describe().round(2).to_dict(),
        "log_area_growth_median": float(
            frames.groupby("track_id").log_area.agg(lambda s: s.iloc[-1] - s.iloc[0]).median()),
        "tracks_per_fold": sp.outer_fold.value_counts().sort_index().to_dict(),
        "crops": crop_path.name,
        "class_mapping": dict(enumerate(sorted(frames.class_name.unique()))),
    }
    models.save_json(summary, out / "data_summary.json")
    print(json.dumps(summary, indent=2, default=str))


def _load_prepared(out: Path, load_crops: bool = True):
    frames = pd.read_parquet(out / "frames.parquet")
    sp = pd.read_csv(out / "splits.csv")
    if not load_crops:
        return frames, sp, None
    crops_name = json.loads((out / "data_summary.json").read_text())["crops"]
    crops = np.load(out / crops_name, mmap_mode="r")
    return frames, sp, crops


# --------------------------------------------------------------------------------------
# train + infer
# --------------------------------------------------------------------------------------
def job_list(cfg, sp, backbones, seeds):
    jobs = []
    for bb in backbones:
        for s in seeds:
            for f in range(int(cfg["split"]["outer_folds"])):
                for j in splits.training_runs(sp, f, cfg):
                    jobs.append((bb, s, f, j))
    return jobs


def train(cfg, out: Path, backbones, seeds, shard, num_shards, device):
    frames, sp, crops = _load_prepared(out)
    n_cls = int(frames.class_id.max()) + 1
    jobs = job_list(cfg, sp, backbones, seeds)
    mine = [j for i, j in enumerate(jobs) if i % num_shards == shard]
    print(f"[train] {len(mine)}/{len(jobs)} jobs on shard {shard} ({device})")
    for bb, s, f, j in mine:
        d = out / "logits" / bb / f"seed{s}" / f"fold{f}"
        done = d / f"{j['name']}.npz"
        if done.is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        arrays = {}
        if bb.endswith(TRACK):                      # anytime track model (prefix + frame logits)
            base = bb[: -len(TRACK)]
            model = track_model.train_track_model(base, crops, frames, j["train"], j["val"], n_cls, cfg,
                                                  seed=s + 1000 * f, device=device)
            for part, ids in j["infer"].items():
                rows, pre, fr = track_model.infer_track_logits(model, base, crops, frames, ids, cfg, device)
                arrays[f"{part}_rows"] = rows
                arrays[f"{part}_logits"] = fr.astype(np.float32)
                arrays[f"{part}_agg_logits"] = pre.astype(np.float32)
        else:
            model = models.train_backbone(bb, crops, frames, j["train"], j["val"], n_cls, cfg,
                                          seed=s + 1000 * f, device=device)
            for part, ids in j["infer"].items():
                rows, lg = models.infer_logits(model, bb, crops, frames, ids, cfg, device)
                arrays[f"{part}_rows"], arrays[f"{part}_logits"] = rows, lg.astype(np.float32)
        np.savez_compressed(done.with_suffix(".tmp.npz"), **arrays)
        done.with_suffix(".tmp.npz").rename(done)
        models.save_json({"backbone": bb, "seed": s, "fold": f, "job": j["name"],
                          "n_train_tracks": len(j["train"]), "n_val_tracks": len(j["val"]),
                          "best_val_frame_acc": getattr(model, "best_val_acc", None),
                          "minutes": (time.time() - t0) / 60}, d / f"{j['name']}.json")
        print(f"[train] done {bb} seed={s} fold={f} {j['name']} in {(time.time() - t0) / 60:.1f} min")
        del model


def benchmark(cfg, out: Path, backbones, device):
    frames = pd.read_parquet(out / "frames.parquet")
    n_cls = int(frames.class_id.max()) + 1
    rows = [models.throughput(b, n_cls, cfg, device)
            for b in dict.fromkeys(bb.replace(TRACK, "") for bb in backbones)]
    pd.DataFrame(rows).to_csv(out / "backbone_cost.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# --------------------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------------------
def _collect(out: Path, frames, part: str, bb: str, seed: int, fold: int):
    """(rows, per-frame logits, prefix logits or None). ``bb`` may carry the suffix
    ``/mean``: a track model evaluated with mean aggregation of its per-frame head."""
    use_agg = not bb.endswith("/mean")
    d = out / "logits" / bb.replace("/mean", "") / f"seed{seed}" / f"fold{fold}"
    rows, logits, agg = [], [], []
    for f in sorted(d.glob("*.npz")) if d.is_dir() else []:
        z = np.load(f)
        if f"{part}_rows" in z:
            rows.append(z[f"{part}_rows"])
            logits.append(z[f"{part}_logits"])
            if use_agg and f"{part}_agg_logits" in z:
                agg.append(z[f"{part}_agg_logits"])
    if not rows:
        return None
    return np.concatenate(rows), np.concatenate(logits), (np.concatenate(agg) if agg else None)


def _variants(backbones):
    """Track models are evaluated twice: prefix head (the method) and mean of frame head."""
    out = []
    for bb in backbones:
        out.append(bb)
        if bb.endswith(TRACK):
            out.append(bb + "/mean")
    return out


def evaluate_all(cfg, out: Path, backbones, seeds, eval_name: str = "eval"):
    frames, sp, _ = _load_prepared(out, load_crops=False)
    e_cfg = cfg.get("evaluate", {})
    budgets = [float(b) for b in e_cfg.get("budgets", [1.5, 2, 3, 4, 6, 8])]
    grid = list(np.round(np.arange(1.0, float(e_cfg.get("auc_max_calls", 12)) + 1e-9, 0.5), 2))
    all_budgets = sorted(set(budgets) | set(grid))
    pol = ["fixed", "confidence", "margin", "stable"] + policies.learned_policies(cfg)
    acc_ratio = float(e_cfg.get("match_end_ratio", 0.99))
    ev = out / eval_name
    ev.mkdir(exist_ok=True)
    rc_pols = e_cfg.get("realized_policies", ["fixed", "confidence", "margin", "stable", "cn", "rac+geo"])
    legacy = bool(e_cfg.get("nominal_budget_tables", True))
    if not legacy:
        pol = list(dict.fromkeys(rc_pols))
    backbones = _variants(backbones)
    store = {}
    per_track, summaries, headroom = [], [], []
    for bb in backbones:
        for s in seeds:
            for f in range(int(cfg["split"]["outer_folds"])):
                tr = _collect(out, frames, "policy", bb, s, f)
                te = _collect(out, frames, "test", bb, s, f)
                if tr is None or te is None:
                    print(f"[evaluate] missing logits {bb} seed={s} fold={f}; skipped")
                    continue
                st_tr = policies.build_steps(frames, tr[0], tr[1], cfg, agg_logits=tr[2])
                st_te = policies.build_steps(frames, te[0], te[1], cfg, agg_logits=te[2])
                scores = {name: evaluate.policy_scores(st_tr, st_te, name, s)
                          for name in dict.fromkeys(pol + rc_pols)}
                for name in rc_pols:
                    store[(bb, s, f, name)] = realized.sweep(st_tr, st_te, name, s, scores[name])
                if legacy:
                    pt, sm = evaluate.run_policies(st_tr, st_te, pol, all_budgets, acc_ratio, seed=s,
                                                   scores=scores)
                    for df in (pt, sm):
                        df["backbone"], df["seed"], df["fold"] = bb, s, f
                    per_track.append(pt)
                    summaries.append(sm)
                # headroom: accuracy of the aggregated and single-frame prediction vs position
                h = st_te.assign(pos=np.round(st_te["t"] / np.maximum(st_te["T"] - 1, 1), 1))
                h = h.groupby("pos").agg(acc_agg=("correct", "mean"),
                                         acc_frame=("correct_cur", "mean")).reset_index()
                h["backbone"], h["seed"], h["fold"] = bb, s, f
                headroom.append(h)
    if not store:
        raise RuntimeError("no logits found; run `train` first")
    _realized_outputs(cfg, store, budgets, ev, out)
    pd.concat(headroom).groupby(["backbone", "pos"])[["acc_agg", "acc_frame"]].mean().reset_index() \
        .to_csv(ev / "headroom_by_position.csv", index=False)
    _headroom_figure(pd.concat(headroom), ev)
    if not legacy:
        print(f"[evaluate] wrote {ev}")
        return
    per_track = pd.concat(per_track, ignore_index=True)
    per_track["operating_point"] = per_track["operating_point"].astype(str)
    per_track.to_parquet(ev / "per_track.parquet", index=False)
    pd.concat(summaries).to_csv(ev / "calibration_summary.csv", index=False)

    table = evaluate.pooled_table(per_track)
    table.to_csv(ev / "budget_table.csv", index=False)
    grid_pts = [f"B={b:g}" for b in grid]
    auc = evaluate.auc_budget(per_track, grid_pts)
    auc.to_csv(ev / "auc_table.csv", index=False)

    groups = sp.set_index("track_id")["group_id"]
    ours = e_cfg.get("ours", "rac+geo")
    contrasts = []
    pairs = [(ours, b) for b in e_cfg.get("baselines", ["margin", "confidence", "stable", "fixed", "cn+geo"])]
    pairs += [tuple(p) for p in e_cfg.get("ablations", [["rac+geo", "rac"], ["cn+geo", "cn"],
                                                        ["rac+geo", "rac-logit+geo"]])]
    n_boot = int(e_cfg.get("bootstrap", 2000))
    for bb in backbones:
        pb = per_track[per_track["backbone"] == bb]
        if pb.empty:
            continue
        for a, b in pairs:
            r = evaluate.auc_bootstrap(pb, groups, a, b, grid_pts, n_boot)
            if r:
                contrasts.append({"backbone": bb, **r})
            for B in budgets:
                r = evaluate.paired_bootstrap(pb, groups, a, b, f"B={B:g}", "correct", n_boot)
                if r:
                    contrasts.append({"backbone": bb, **r})
            r = evaluate.paired_bootstrap(pb, groups, a, b, "match_end", "calls", n_boot)
            if r:
                contrasts.append({"backbone": bb, **r})
    pd.DataFrame(contrasts).to_csv(ev / "contrasts.csv", index=False)
    _figures(table, grid_pts, ev)
    _report(cfg, table, auc, pd.DataFrame(contrasts), budgets, ev)
    print(f"[evaluate] wrote {ev}")


def _headroom_figure(headroom, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = headroom.groupby(["backbone", "pos"])[["acc_agg", "acc_frame"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for bb, g in h.groupby("backbone"):
        axes[0].plot(g["pos"], 100 * g["acc_frame"], marker="o", ms=3, label=bb)
        axes[1].plot(g["pos"], 100 * g["acc_agg"], marker="o", ms=3, label=bb)
    axes[0].set_title("single-frame accuracy")
    axes[1].set_title("accumulated evidence (mean logits / prefix)")
    for ax in axes:
        ax.set_xlabel("position in track (0 = first view, 1 = last)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (%)")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(ev / "fig_headroom.png", dpi=180)
    plt.close(fig)


def _realized_outputs(cfg, store, budgets, ev, out=None):
    """Primary endpoint: accuracy vs *realized* calls; budget violation, static vs paced."""
    e_cfg = cfg.get("evaluate", {})
    eta = float(e_cfg.get("pacing_eta", 0.02))
    summ, pac = realized.summary(store, budgets, eta)
    summ.to_csv(ev / "realized_summary.csv", index=False)
    pac.to_csv(ev / "realized_pacing.csv", index=False)
    n_boot = int(e_cfg.get("realized_bootstrap", 0))
    bbs = sorted({b for (b, _, _, _) in store})
    pairs = []
    for bb in bbs:
        pairs += [((bb, "cn"), (bb, "confidence")), ((bb, "cn"), (bb, "fixed")),
                  ((bb, "rac+geo"), (bb, "cn"))]
        if bb.endswith(TRACK):
            base = bb[: -len(TRACK)]
            for p in ("cn", "confidence", "fixed"):
                pairs.append(((bb, p), (base, p)))          # track model vs frame model
                pairs.append(((bb, p), (bb + "/mean", p)))  # prefix head vs mean of frame head
    rows = []
    if n_boot <= 0:
        pairs = []                                   # confidence intervals switched off
    for a, b in pairs:
        if (a[0], a[1]) in {(k[0], k[3]) for k in store} and (b[0], b[1]) in {(k[0], k[3]) for k in store}:
            r = realized.bootstrap(store, a, b, n_boot)
            if r:
                rows.append(r)
    con = pd.DataFrame(rows)
    con.to_csv(ev / "realized_contrasts.csv", index=False)
    realized.figure(store, ev / "fig_realized_curves.png")
    cost_file = (out / "backbone_cost.csv") if out is not None else None
    if cost_file is not None and cost_file.is_file():
        cost = pd.read_csv(cost_file).set_index("backbone")["ms_b1_median"].to_dict()
        ms = realized.cost_table(summ, cost)
        ms.to_csv(ev / "realized_ms.csv", index=False)
        realized.figure_ms(store, cost, ev / "fig_accuracy_vs_ms.png")
        summ = summ.merge(ms[["backbone", "policy", "ms_per_call", "ms_to_99"]], on=["backbone", "policy"], how="left")
        summ.to_csv(ev / "realized_summary.csv", index=False)
    lines = ["# Realized-cost results (primary endpoint)", "",
             "RC-AUC = mean accuracy on the realized-calls grid 1..8; calls_to_99 = realized calls needed "
             "to reach 99% of the last-view accuracy; violation = mean |realized - budget| / budget.", "",
             summ.round(2).to_markdown(index=False), ""]
    if not con.empty:
        lines += ["## Paired group-bootstrap contrasts", "", con.round(3).to_markdown(index=False), ""]
    (ev / "realized_summary.md").write_text("\n".join(lines))
    print(summ.round(2).to_string(index=False))


def _figures(table, grid_pts, ev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bbs = sorted(table["backbone"].unique())
    fig, axes = plt.subplots(1, len(bbs), figsize=(4.2 * len(bbs), 3.4), squeeze=False)
    for ax, bb in zip(axes[0], bbs):
        t = table[(table.backbone == bb) & table.operating_point.isin(grid_pts)]
        for p, g in t.groupby("policy"):
            g = g.sort_values("calls")
            ax.plot(g["calls"], g["accuracy"], marker=".", lw=2.2 if "rac" in p else 1.2, label=p)
        ax.set_title(bb)
        ax.set_xlabel("mean classifier calls per track")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(ev / "fig_accuracy_latency.png", dpi=180)
    plt.close(fig)


def _report(cfg, table, auc, contrasts, budgets, ev):
    lines = [f"# Direction A results — {cfg['dataset']}", ""]
    lines += ["## Area under the calibrated accuracy-latency curve (AUC-B, %)", "",
              auc.sort_values(["backbone", "auc_b"], ascending=[True, False]).round(2).to_markdown(index=False), ""]
    pts = [f"B={b:g}" for b in budgets] + ["match_end"]
    t = table[table.operating_point.isin(pts)].round(2)
    lines += ["## Accuracy at matched latency budgets (thresholds calibrated on policy tracks)", "",
              t.to_markdown(index=False), ""]
    if not contrasts.empty:
        lines += ["## Paired cluster-bootstrap contrasts (accuracy in pp; calls for match_end)", "",
                  contrasts.round(3).to_markdown(index=False), ""]
    (ev / "summary.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------------------
# PACE replay export and bootstrap CI (from cached logits only)
# --------------------------------------------------------------------------------------
def discover_logits(out: Path) -> tuple[list[str], list[int]]:
    """Discover available backbones and seeds inside ``<out>/logits``."""
    logits_dir = out / "logits"
    if not logits_dir.is_dir():
        return [], []
    bbs = sorted(p.name for p in logits_dir.iterdir() if p.is_dir())
    seed_sets = []
    for bb in bbs:
        s_here = {
            int(p.name[4:])
            for p in (logits_dir / bb).iterdir()
            if p.is_dir() and p.name.startswith("seed") and p.name[4:].isdigit()
        }
        if s_here:
            seed_sets.append(s_here)
    seeds = sorted(set.intersection(*seed_sets)) if seed_sets else []
    return bbs, seeds


def build_realized_store(cfg: dict, out: Path, backbones: list[str], seeds: list[int],
                         scorers: list[str]) -> dict:
    """Build realized-cost ``sweep()`` store from cached logits without touching ``crops_*.npy``."""
    frames, _, _ = _load_prepared(out, load_crops=False)
    n_folds = int(cfg["split"]["outer_folds"])
    store = {}
    for bb in _variants(backbones):
        for s in seeds:
            for f in range(n_folds):
                tr = _collect(out, frames, "policy", bb, s, f)
                te = _collect(out, frames, "test", bb, s, f)
                if tr is None or te is None:
                    print(f"[pace-ci] missing logits {bb} seed={s} fold={f}; skipped")
                    continue
                st_tr = policies.build_steps(frames, tr[0], tr[1], cfg, agg_logits=tr[2])
                st_te = policies.build_steps(frames, te[0], te[1], cfg, agg_logits=te[2])
                for name in scorers:
                    sc = evaluate.policy_scores(st_tr, st_te, name, s)
                    store[(bb, s, f, name)] = realized.sweep(st_tr, st_te, name, s, sc)
    if not store:
        raise RuntimeError(f"No logits found under {out / 'logits'} for {backbones} / {seeds}")
    return store


def compare_with_reference_pacing(ci_df: pd.DataFrame, ref_csv: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare ``config`` rows from ``ci_df`` against a reference ``realized_pacing.csv``."""
    cfg_rows = ci_df[ci_df["scope"] == "config"].copy()
    cfg_rows["budget_f"] = cfg_rows["budget"].astype(float)
    ref = pd.read_csv(ref_csv)
    ref = ref.rename(columns={"policy": "scorer"}).copy()
    ref["budget_f"] = ref["budget"].astype(float)
    merged = cfg_rows.merge(
        ref,
        on=["backbone", "scorer", "budget_f"],
        suffixes=("_new", "_ref"),
        how="inner",
    )
    max_diffs: dict[str, float] = {}
    for col in ("static_calls", "static_acc", "paced_calls", "paced_acc"):
        diff = (merged[f"{col}_new"] - merged[f"{col}_ref"]).abs()
        merged[f"{col}_diff"] = diff
        max_diffs[col] = float(diff.max()) if len(diff) else float("nan")
    return merged, max_diffs


def pace_ci(
    cfg: dict,
    out: Path,
    backbones: list[str],
    seeds: list[int],
    scorers: list[str],
    budgets: list[float],
    eta: float = 0.02,
    orders: int = 3,
    n_boot: int = 2000,
    boot_seed: int = 17,
    eval_name: str = "eval_pace",
    compare_ref: Path | None = None,
    skip_parquet: bool = False,
    store: dict | None = None,
) -> dict:
    """Run track-level replay export + paired group-bootstrap CIs for Static vs PACE."""
    t0 = time.time()
    dataset = str(cfg["dataset"])
    if store is None:
        store = build_realized_store(cfg, out, backbones, seeds, scorers)

    ev = out / eval_name
    ev.mkdir(parents=True, exist_ok=True)
    eval_bbs = sorted({b for (b, _, _, p) in store if p in scorers})

    replay_df = None
    parquet_path = ev / "pace_replay_tracks.parquet"
    if not skip_parquet:
        replay_df = realized.export_pace_replay(
            store,
            dataset=dataset,
            budgets=budgets,
            scorers=scorers,
            backbones=eval_bbs,
            seeds=seeds,
            eta=eta,
            orders=orders,
        )
        replay_df.to_parquet(parquet_path, index=False)

    ci_df, order_ci_df = realized.pace_effect_bootstrap(
        store,
        dataset=dataset,
        budgets=budgets,
        scorers=scorers,
        backbones=eval_bbs,
        seeds=seeds,
        eta=eta,
        orders=orders,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
    ci_path = ev / "pace_effect_ci.csv"
    order_ci_path = ev / "pace_order_ci.csv"
    ci_df.to_csv(ci_path, index=False)
    order_ci_df.to_csv(order_ci_path, index=False)

    repro_df = None
    max_diffs: dict[str, float] = {}
    repro_note = None
    if compare_ref is not None and compare_ref.is_file():
        repro_df, max_diffs = compare_with_reference_pacing(ci_df, compare_ref)
        repro_note = (
            f"Reference check vs `{compare_ref.name}` ({len(repro_df)} matched rows): "
            + ", ".join(f"max |Δ{k}|={v:.3e}" for k, v in max_diffs.items())
        )

    md = realized.pace_summary_markdown(ci_df, order_ci_df, repro_note=repro_note)
    md_path = ev / "pace_summary.md"
    md_path.write_text(md, encoding="utf-8")

    elapsed = time.time() - t0
    print(f"[pace-ci] {dataset} scorers={scorers} n_boot={n_boot} finished in {elapsed:.1f}s -> {ev}")
    if repro_note:
        print(f"[pace-ci] {repro_note}")
    return {
        "store": store,
        "replay_df": replay_df,
        "ci_df": ci_df,
        "order_ci_df": order_ci_df,
        "repro_df": repro_df,
        "max_diffs": max_diffs,
        "eval_dir": ev,
        "elapsed_s": elapsed,
    }


# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "train", "evaluate", "benchmark", "pace-ci", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbones", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-name", default=None, help="output subfolder (default: eval, or eval_pace for pace-ci)")
    ap.add_argument("--scorers", default="cn", help="comma-separated scorers for pace-ci")
    ap.add_argument("--budgets", default=None, help="comma-separated target budgets override")
    ap.add_argument("--eta", type=float, default=None, help="pacing step size override (default from config)")
    ap.add_argument("--orders", type=int, default=3, help="number of stream arrival orders for pace-ci")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap draws for pace-ci")
    ap.add_argument("--boot-seed", type=int, default=17, help="bootstrap RNG seed for pace-ci")
    ap.add_argument("--compare-ref", default=None, help="optional reference realized_pacing.csv to compare against")
    ap.add_argument("--skip-parquet", action="store_true", help="skip writing pace_replay_tracks.parquet")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(a.out)
    bbs = _csv(a.backbones) or cfg.get("backbones", ["resnet18"])
    seeds = _csv(a.seeds, int) or cfg.get("seeds", [17])
    eval_name = a.eval_name or ("eval_pace" if a.command == "pace-ci" else "eval")
    if a.command in ("prepare", "all"):
        prepare(cfg, a.data or cfg.get("data", ""), out, a.workers)
    if a.command in ("train", "all"):
        train(cfg, out, bbs, seeds, a.shard, a.num_shards, a.device)
    if a.command == "benchmark":
        benchmark(cfg, out, bbs, a.device)
    if a.command in ("evaluate", "all"):
        evaluate_all(cfg, out, bbs, seeds, eval_name)
    if a.command == "pace-ci":
        e_cfg = cfg.get("evaluate", {})
        budgets = _csv(a.budgets, float) or [float(b) for b in e_cfg.get("budgets", [1.5, 2, 3, 4, 6, 8])]
        scorers = _csv(a.scorers) or ["cn"]
        eta = float(e_cfg.get("pacing_eta", 0.02)) if a.eta is None else float(a.eta)
        ref = Path(a.compare_ref) if a.compare_ref else None
        pace_ci(
            cfg,
            out,
            bbs,
            seeds,
            scorers=scorers,
            budgets=budgets,
            eta=eta,
            orders=a.orders,
            n_boot=a.n_boot,
            boot_seed=a.boot_seed,
            eval_name=eval_name,
            compare_ref=ref,
            skip_parquet=a.skip_parquet,
        )


if __name__ == "__main__":
    main()
