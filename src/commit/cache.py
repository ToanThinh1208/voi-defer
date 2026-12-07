"""Crop every frame once and store all crops in a single uint8 array (``crops.npy``).

Training several backbones for several seeds re-reads every frame many times; decoding
full-resolution LISA/DTLD frames each time would dominate the Kaggle budget.
"""
from __future__ import annotations

import atexit
import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_ZIP_CACHE: dict[str, zipfile.ZipFile] = {}


def _close_zip_cache() -> None:
    for zf in list(_ZIP_CACHE.values()):
        try:
            zf.close()
        except Exception:
            pass
    _ZIP_CACHE.clear()


atexit.register(_close_zip_cache)


def _read_rgb(path: str, cfg: dict) -> Image.Image:
    if "::" in path:
        zip_path, member = path.split("::", 1)
        zf = _ZIP_CACHE.get(zip_path)
        if zf is None:
            zf = zipfile.ZipFile(zip_path, "r")
            _ZIP_CACHE[zip_path] = zf
        with Image.open(io.BytesIO(zf.read(member))) as im:
            return im.convert("RGB")
    p = path.lower()
    if p.endswith((".tif", ".tiff")):
        import cv2  # DTLD: 12-bit Bayer stored in 16-bit TIFF

        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise OSError(path)
        if raw.ndim == 2:
            pattern = cfg.get("dtld", {}).get("bayer", "GB")
            code = getattr(cv2, f"COLOR_BAYER_{pattern}2RGB")
            raw = cv2.cvtColor(raw, code)
        if raw.dtype == np.uint16:
            shift = int(cfg.get("dtld", {}).get("bit_shift", 4))
            raw = np.clip(np.right_shift(raw, shift), 0, 255).astype(np.uint8)
        return Image.fromarray(raw)
    with Image.open(path) as im:
        return im.convert("RGB")


def _crop_one(im: Image.Image, box, size: int, pad: float, min_ctx: float) -> np.ndarray:
    if box is not None and np.all(np.isfinite(box)):
        x1, y1, x2, y2 = box
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        side = max(bw, bh) * (1 + 2 * pad)
        side = max(side, min_ctx)                 # tiny boxes keep a little context
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        im = im.crop((int(np.floor(cx - side / 2)), int(np.floor(cy - side / 2)),
                      int(np.ceil(cx + side / 2)), int(np.ceil(cy + side / 2))))
    im = im.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _work(args):
    path, items, size, pad, min_ctx, cfg = args
    im = _read_rgb(path, cfg)
    return [(i, _crop_one(im, box, size, pad, min_ctx)) for i, box in items]


def cache_key(frames_df: pd.DataFrame, cfg: dict) -> str:
    c = cfg.get("cache", {})
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(
        frames_df[["track_id", "t", "path", "x1", "y1", "x2", "y2"]], index=False).values.tobytes())
    h.update(json.dumps(c, sort_keys=True).encode())
    return h.hexdigest()[:12]


def build_cache(frames_df: pd.DataFrame, cfg: dict, out_dir: Path, workers: int = 4) -> Path:
    c = cfg.get("cache", {})
    size = int(c.get("size", 96))
    pad = float(c.get("pad", 0.15))
    min_ctx = float(c.get("min_context_px", 16))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(frames_df, cfg)
    path = out_dir / f"crops_{key}.npy"
    if path.is_file():
        return path
    arr = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8,
                                    shape=(len(frames_df), size, size, 3))
    try:
        boxes = frames_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        jobs = []
        for p, idx in frames_df.groupby("path").indices.items():
            jobs.append((p, [(int(i), boxes[i]) for i in idx], size, pad, min_ctx, cfg))
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                for res in ex.map(_work, jobs, chunksize=16):
                    for i, a in res:
                        arr[i] = a
        else:
            for j in jobs:
                for i, a in _work(j):
                    arr[i] = a
        arr.flush()
    finally:
        _close_zip_cache()
        del arr
    path.with_suffix(".tmp.npy").rename(path)
    _preview(np.load(path, mmap_mode="r"), frames_df, out_dir / "crop_preview.png")
    return path


def _preview(arr: np.ndarray, frames_df: pd.DataFrame, dest: Path, n_tracks: int = 8) -> None:
    """Grid: rows = tracks, columns = observations. Check it before training (DTLD Bayer!)."""
    tracks = frames_df["track_id"].drop_duplicates().sample(
        min(n_tracks, frames_df["track_id"].nunique()), random_state=0)
    s = arr.shape[1]
    cols = 8
    canvas = np.full((len(tracks) * s, cols * s, 3), 255, np.uint8)
    for r, tid in enumerate(tracks):
        idx = np.flatnonzero(frames_df["track_id"].to_numpy() == tid)
        pick = idx[np.unique(np.linspace(0, len(idx) - 1, cols).round().astype(int))]
        for c, i in enumerate(pick):
            canvas[r * s:(r + 1) * s, c * s:(c + 1) * s] = arr[i]
    Image.fromarray(canvas).save(dest)
