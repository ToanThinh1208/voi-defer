"""Build one long table of *all* annotated frames per track, for every dataset.

Output schema (one row per frame, ``frames_df``):

    dataset, track_id, group_id, class_id, class_name, t, n_frames, frame_num, elapsed,
    path, x1, y1, x2, y2, img_w, img_h, log_area, speed, lighting

* ``t`` is the 0-based observation index inside the (possibly subsampled) track; the
  policy pays one classifier call per observation.
* ``group_id`` is the unit that must never be split across train/test (source video,
  clip, DTLD route ...).
* ``x1..y2`` are NaN when the whole image is the object crop.
* ``log_area`` is the log of the annotated box area in source pixels; it is the only
  geometric signal the policies may use, and only up to the current ``t``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

FRAME_COLS = [
    "dataset", "track_id", "group_id", "class_id", "class_name", "t", "n_frames", "frame_num",
    "elapsed", "path", "x1", "y1", "x2", "y2", "img_w", "img_h", "log_area", "speed", "lighting",
]
GTSRB_NAME = re.compile(r"(\d{5})_(\d{5})_(\d{5})\.(png|ppm|jpg)$", re.IGNORECASE)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _subsample(n: int, max_frames: int) -> np.ndarray:
    """Indices that keep the whole approach (first and last frame) when a track is long."""
    if max_frames <= 0 or n <= max_frames:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max_frames)).astype(int))


def _finish(rows: list[dict], cfg: dict, dataset: str) -> pd.DataFrame:
    """Apply length limits, subsampling and class filtering; return a clean frames table."""
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"no frames extracted for {dataset}")
    s_cfg = cfg.get("sequence", {})
    min_frames = int(s_cfg.get("min_frames", 5))
    max_frames = int(s_cfg.get("max_frames", 30))
    min_tracks_per_class = int(s_cfg.get("min_tracks_per_class", 6))

    out = []
    for _, g in df.sort_values(["track_id", "frame_num"]).groupby("track_id", sort=True):
        g = g.drop_duplicates("frame_num")
        if len(g) < min_frames:
            continue
        g = g.iloc[_subsample(len(g), max_frames)].copy()
        g["t"] = np.arange(len(g))
        g["n_frames"] = len(g)
        g["elapsed"] = g["frame_num"].to_numpy() - g["frame_num"].iloc[0]
        out.append(g)
    if not out:
        raise ValueError(f"no track of {dataset} has >= {min_frames} frames")
    df = pd.concat(out, ignore_index=True)
    if s_cfg.get("group_by", "source") == "track":
        df["group_id"] = df["track_id"]       # fallback when the source has too few videos

    counts = df.drop_duplicates("track_id")["class_name"].value_counts()
    keep = sorted(counts[counts >= min_tracks_per_class].index.tolist())
    df = df[df["class_name"].isin(keep)].copy()
    df["class_id"] = df["class_name"].map({c: i for i, c in enumerate(keep)}).astype(int)
    df["dataset"] = dataset
    for col in FRAME_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[FRAME_COLS].sort_values(["track_id", "t"]).reset_index(drop=True)
    return df


def tracks_table(frames_df: pd.DataFrame) -> pd.DataFrame:
    """One row per track (class, group, length)."""
    g = frames_df.groupby("track_id", sort=True)
    return pd.DataFrame({
        "track_id": g.size().index,
        "group_id": g["group_id"].first().to_numpy(),
        "class_id": g["class_id"].first().to_numpy(),
        "class_name": g["class_name"].first().to_numpy(),
        "n_frames": g.size().to_numpy(),
        "lighting": g["lighting"].first().to_numpy(),
    }).reset_index(drop=True)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# GTSRB: Train.csv, every track has ~30 frames ordered from far to near
# --------------------------------------------------------------------------------------
def load_gtsrb(root: Path, cfg: dict) -> pd.DataFrame:
    root = Path(root)
    cands = sorted(root.rglob("Train.csv"))
    if not cands:
        raise FileNotFoundError(f"Train.csv not found under {root}")
    csv_path = cands[0]
    base = csv_path.parent
    src = pd.read_csv(csv_path)
    cols = ["ClassId", "Path", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]
    rows = []
    for label, rel, w, h, x1, y1, x2, y2 in src[cols].itertuples(index=False, name=None):
        m = GTSRB_NAME.search(str(rel))
        if not m:
            continue
        cls, trk, frm = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if cls != int(label) or not (x2 > x1 and y2 > y1):
            continue
        rows.append({
            "track_id": f"gtsrb_{cls:05d}_{trk:05d}",
            "group_id": f"gtsrb_{cls:05d}_{trk:05d}",
            "class_name": f"{cls:02d}",
            "frame_num": frm,
            "path": str((base / str(rel)).resolve()),
            # GTSRB images are already crops around the sign: use the whole image.
            "x1": np.nan, "y1": np.nan, "x2": np.nan, "y2": np.nan,
            "img_w": float(w), "img_h": float(h),
            "log_area": float(np.log((x2 - x1) * (y2 - y1))),
            "speed": np.nan, "lighting": "day",
        })
    df = pd.DataFrame(rows)
    if cfg.get("sequence", {}).get("dedup_pixels", True) and not df.empty:
        # Drop every track that shares an identical frame file with another track.
        df["md5"] = [_md5(Path(p)) for p in df["path"]]
        owners = df.groupby("md5")["track_id"].nunique()
        shared = set(owners[owners > 1].index)
        bad_tracks = set(df.loc[df["md5"].isin(shared), "track_id"])
        df = df[~df["track_id"].isin(bad_tracks)].drop(columns="md5")
    return _finish(df.to_dict("records"), cfg, "gtsrb")


# --------------------------------------------------------------------------------------
# LISA Traffic Sign / Light: reuse the legacy parser and its hook that exposes all frames
# --------------------------------------------------------------------------------------
def load_lisa(root: Path, cfg: dict, which: str) -> pd.DataFrame:
    from voi import lisa as L

    sink: list[dict] = []
    lcfg = {"lisa": dict(cfg.get("lisa", {})), "_sequence_sink": sink}
    if which == "lisa_sign":
        pairs, _, _ = L.scan_lisa_sign_tracks_pre_dedup(Path(root), lcfg)
    elif which == "lisa_light":
        pairs, _, _ = L.scan_lisa_light_tracks_pre_dedup(Path(root), lcfg)
    else:
        raise ValueError(which)
    kept = dict(zip(pairs["track_id"], pairs["class_name"]))
    size_cache: dict[str, tuple[int, int]] = {}
    rows = []
    for ent in sink:
        tid = ent["track_id"]
        if tid not in kept:
            continue
        cname = kept[tid]
        for fnum, f in sorted(ent["frames"].items()):
            if str(f["tag"]) != cname:          # state change inside a light track
                continue
            rel, _err = L._resolve_lisa_image_path(
                ent["root"], f["csv_dir"], f["raw_fn"], ent["by_rel"], ent["by_name"],
                f["clip_hint"], hash_cache=ent["hash_cache"])
            if rel is None:
                continue
            p = Path(ent["root"]) / rel
            key = str(p.parent)
            if key not in size_cache:
                with Image.open(p) as im:
                    size_cache[key] = im.size
            w, h = size_cache[key]
            b = L._clamp_bbox_to_image(f["bbox"], w, h, ent["min_roi_side_px"])
            if b is None:
                continue
            rows.append({
                "track_id": f"{which}_{tid}",
                # Source video (sign) or clip (light): never split across train/test.
                "group_id": f"{which}|{ent['origin_file']}",
                "class_name": cname,
                "frame_num": int(fnum),
                "path": str(p.resolve()),
                "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                "img_w": float(w), "img_h": float(h),
                "log_area": float(np.log((b[2] - b[0]) * (b[3] - b[1]))),
                "speed": np.nan, "lighting": ent["lighting_condition"],
            })
    return _finish(rows, cfg, which)


# --------------------------------------------------------------------------------------
# DriveU Traffic Light Dataset (DTLD v2.0 JSON). Track ids are given by the annotation.
# --------------------------------------------------------------------------------------
def _dtld_remap(image_path: str, root: Path, top_dirs: set[str]) -> Path | None:
    parts = Path(str(image_path).replace("\\", "/")).parts
    for i, part in enumerate(parts):
        if part in top_dirs:
            cand = root.joinpath(*parts[i:])
            if cand.is_file():
                return cand
    cand = root / Path(image_path).name
    return cand if cand.is_file() else None


def load_dtld(root: Path, cfg: dict) -> pd.DataFrame:
    """Parse DTLD v2 label JSONs. Verify the first run with ``crop_preview.png``.

    Filters (``cfg['dtld']``): front-facing, not occluded, stable state in ``states``,
    minimum box height. Class = light state (or state + pictogram if ``class_key``
    is ``state_pictogram``). Group = route folder (e.g. ``Berlin1``) to avoid scene leakage.
    """
    root = Path(root)
    d_cfg = cfg.get("dtld", {})
    states = set(d_cfg.get("states", ["red", "yellow", "green", "red_yellow"]))
    min_h = float(d_cfg.get("min_box_height", 6))
    class_key = d_cfg.get("class_key", "state")
    keep_cities = set(d_cfg.get("cities", []) or [])
    json_files = [Path(p) for p in d_cfg.get("label_files", [])] or sorted(root.rglob("*.json"))
    top_dirs = {p.name for p in root.iterdir() if p.is_dir()}
    if not json_files:
        raise FileNotFoundError(f"no DTLD label json under {root}")

    rows = []
    for jf in json_files:
        jf = jf if jf.is_absolute() else root / jf
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)
        images = data.get("images", data if isinstance(data, list) else [])
        for img in images:
            p = _dtld_remap(img.get("image_path", ""), root, top_dirs)
            if p is None:
                continue
            rel_parts = p.relative_to(root).parts
            city = rel_parts[0] if rel_parts else "?"
            if keep_cities and city not in keep_cities:
                continue
            route = rel_parts[1] if len(rel_parts) > 2 else city
            seq = rel_parts[-2] if len(rel_parts) > 1 else "?"
            ts = float(img.get("time_stamp", 0.0) or 0.0)
            speed = img.get("velocity", np.nan)
            for lab in img.get("labels", []):
                att = lab.get("attributes", {})
                if att.get("direction", "front") != "front":
                    continue
                if att.get("occlusion", "not_occluded") != "not_occluded":
                    continue
                state = att.get("state")
                if state not in states:
                    continue
                x, y, w, h = (float(lab.get(k, 0)) for k in ("x", "y", "w", "h"))
                if h < min_h or w <= 0:
                    continue
                cname = state if class_key == "state" else f"{state}|{att.get('pictogram', '?')}"
                rows.append({
                    "track_id": f"dtld|{route}|{seq}|{lab.get('track_id', lab.get('unique_id'))}",
                    "group_id": f"dtld|{city}|{route}",
                    "class_name": cname,
                    "frame_num": ts,
                    "path": str(p.resolve()),
                    "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                    "img_w": np.nan, "img_h": np.nan,
                    "log_area": float(np.log(w * h)),
                    "speed": float(speed) if speed is not None else np.nan,
                    "lighting": "day",
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("DTLD: no label survived the filters; check paths and cfg['dtld']")
    # A track whose state changes is a different recognition problem: drop it.
    n_states = df.groupby("track_id")["class_name"].nunique()
    df = df[df["track_id"].isin(n_states[n_states == 1].index)]
    out = _finish(df.to_dict("records"), cfg, "dtld")
    # DTLD frame_num holds timestamps (s); elapsed is therefore in seconds.
    return out


# --------------------------------------------------------------------------------------
# Synthetic approaching objects for CPU smoke tests
# --------------------------------------------------------------------------------------
def make_synthetic(dest: Path, n_tracks_per_class: int = 12, n_classes: int = 4,
                   n_frames: int = 12, seed: int = 0) -> Path:
    """Objects grow along the track; the class pattern becomes readable only when large."""
    dest = Path(dest)
    marker = dest / "synthetic_index.csv"
    if marker.is_file():
        return dest
    rng = np.random.default_rng(seed)
    dest.mkdir(parents=True, exist_ok=True)
    W = H = 96
    rows = []
    for c in range(n_classes):
        for k in range(n_tracks_per_class):
            tid = f"syn_{c}_{k:03d}"
            group = f"syn_g{k % 6}"
            cx, cy = rng.uniform(30, 66, 2)
            s0, s1 = rng.uniform(6, 10), rng.uniform(30, 44)
            for t in range(n_frames):
                s = s0 + (s1 - s0) * t / (n_frames - 1)
                im = Image.new("RGB", (W, H), tuple(int(v) for v in rng.integers(60, 120, 3)))
                d = ImageDraw.Draw(im)
                box = (cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)
                d.rectangle(box, fill=(220, 220, 220))
                n_lines = 2 + c
                for j in range(n_lines):       # class = number of stripes
                    yy = box[1] + (j + 1) * s / (n_lines + 1)
                    d.line((box[0] + 1, yy, box[2] - 1, yy), fill=(20, 20, 20), width=1)
                im = im.filter(ImageFilter.GaussianBlur(1.2))
                arr = np.asarray(im).astype(np.int16) + rng.integers(-12, 12, (H, W, 3))
                im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                p = dest / f"{tid}_{t:02d}.png"
                im.save(p)
                rows.append({"track_id": tid, "group_id": group, "class_name": f"c{c}",
                             "frame_num": t, "path": str(p.resolve()),
                             "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                             "img_w": W, "img_h": H, "log_area": float(np.log(s * s)),
                             "speed": np.nan, "lighting": "day"})
    pd.DataFrame(rows).to_csv(marker, index=False)
    return dest


def load_synthetic(root: Path, cfg: dict) -> pd.DataFrame:
    root = make_synthetic(Path(root), **cfg.get("synthetic", {}))
    rows = pd.read_csv(root / "synthetic_index.csv").to_dict("records")
    return _finish(rows, cfg, "synthetic")


LOADERS = {
    "gtsrb": load_gtsrb,
    "lisa_sign": lambda r, c: load_lisa(r, c, "lisa_sign"),
    "lisa_light": lambda r, c: load_lisa(r, c, "lisa_light"),
    "dtld": load_dtld,
    "synthetic": load_synthetic,
}


def build_frames(dataset: str, root: Path, cfg: dict) -> pd.DataFrame:
    if dataset not in LOADERS:
        raise ValueError(f"unknown dataset {dataset}; choose from {sorted(LOADERS)}")
    return LOADERS[dataset](Path(root), cfg)
