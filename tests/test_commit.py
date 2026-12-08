"""Fast protocol tests for direction A (no GPU, no torch needed except the last test)."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from commit import cache, evaluate, policies, run, sequences, splits  # noqa: E402


def _fake_steps(n_tracks=60, T=10, C=4, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n_tracks):
        label = i % C
        signal = np.linspace(0.2, 3.0, T)[:, None] * np.eye(C)[label]
        logits = signal + rng.normal(0, 1.0, (T, C))
        la = np.linspace(3, 6, T) + rng.normal(0, 0.05, T)
        parts.append(policies.track_steps(f"t{i:03d}", logits, label, la, np.full(T, np.nan),
                                          np.arange(T, dtype=float), "mean", 3, f"g{i % 12}"))
    return pd.concat(parts, ignore_index=True)


class TestCausality(unittest.TestCase):
    def test_features_ignore_future_frames(self):
        rng = np.random.default_rng(1)
        T, C = 8, 5
        lg = rng.normal(size=(T, C))
        la = np.linspace(2, 5, T)
        a = policies.track_steps("x", lg, 0, la, np.full(T, np.nan), np.arange(T), "mean", 2)
        lg2, la2 = lg.copy(), la.copy()
        lg2[5:] += 10 * rng.normal(size=(T - 5, C))
        la2[5:] += 3
        b = policies.track_steps("x", lg2, 0, la2, np.full(T, np.nan), np.arange(T), "mean", 2)
        cols = policies.PROB_FEATS + policies.GEO_FEATS + ["pred", "correct"]
        pd.testing.assert_frame_equal(a.loc[:4, cols], b.loc[:4, cols])


class TestStopping(unittest.TestCase):
    def test_fixed_and_extremes(self):
        st = _fake_steps(n_tracks=5, T=6)
        s = policies.Scorer("fixed").score(st)
        idx = policies.stop_index(st, s, np.array([-np.inf, 0, 2, 99, np.inf]))
        t = st["t"].to_numpy()[idx]
        np.testing.assert_array_equal(t[:, 0], 0)
        np.testing.assert_array_equal(t[:, 1], 0)
        np.testing.assert_array_equal(t[:, 2], 2)
        np.testing.assert_array_equal(t[:, 3], 5)      # forced commit at the last frame
        np.testing.assert_array_equal(t[:, 4], 5)

    def test_commit_is_first_crossing(self):
        st = _fake_steps(n_tracks=3, T=6)
        score = np.tile([0.1, 0.5, 0.2, 0.9, 0.3, 0.95], 3)
        idx = policies.stop_index(st, score, np.array([0.4, 0.8]))
        np.testing.assert_array_equal(st["t"].to_numpy()[idx][:, 0], 1)
        np.testing.assert_array_equal(st["t"].to_numpy()[idx][:, 1], 3)


class TestEvaluation(unittest.TestCase):
    def test_learned_policies_run_and_calibrate(self):
        tr, te = _fake_steps(80, seed=1), _fake_steps(40, seed=2)
        pt, sm = evaluate.run_policies(tr, te, ["fixed", "margin", "rac+geo"], [1.5, 3.0], 0.99, 0)
        self.assertEqual(set(pt.policy), {"fixed", "margin", "rac+geo"})
        n = te["track_id"].nunique()
        self.assertEqual(len(pt[(pt.policy == "margin") & (pt.operating_point == "B=3")]), n)
        fx = sm[(sm.policy == "fixed") & (sm.operating_point == "B=3")].iloc[0]
        self.assertLessEqual(fx["train_calls"], 3.0 + 1e-9)

    def test_bootstrap_zero_for_identical_policies(self):
        te = _fake_steps(30)
        pt, _ = evaluate.run_policies(te, te, ["margin"], [2.0], 0.99, 0)
        a = pt.assign(seed=17, backbone="x")
        b = a.assign(policy="copy")
        both = pd.concat([a, b])
        r = evaluate.paired_bootstrap(both, te.groupby("track_id")["group_id"].first(), "margin", "copy", "B=2")
        self.assertAlmostEqual(r["diff"], 0.0)
        self.assertAlmostEqual(r["ci_low"], 0.0)


class TestSplits(unittest.TestCase):
    def _tracks(self):
        rng = np.random.default_rng(0)
        n = 240
        return pd.DataFrame({"track_id": [f"t{i}" for i in range(n)],
                             "group_id": [f"g{i // 4}" for i in range(n)],
                             "class_id": rng.integers(0, 4, n), "n_frames": 10})

    def test_group_disjoint_roles(self):
        cfg = {"split": {"outer_folds": 3, "seed": 1}}
        sp = splits.assign_splits(self._tracks(), cfg)
        for f in range(3):
            roles = sp.groupby("group_id")[f"role_f{f}"].nunique()
            self.assertTrue((roles == 1).all(), "a group spans two roles")
            job = splits.training_runs(sp, f, cfg)[0]
            self.assertFalse(set(job["train"]) & set(job["infer"]["test"]))
            self.assertFalse(set(job["train"]) & set(job["infer"]["policy"]))

    def test_crossfit_covers_training_tracks_once(self):
        cfg = {"split": {"outer_folds": 3, "seed": 1, "crossfit_k": 3}}
        sp = splits.assign_splits(self._tracks(), cfg)
        jobs = splits.training_runs(sp, 0, cfg)
        pol = np.concatenate([j["infer"]["policy"] for j in jobs if "policy" in j["infer"]])
        self.assertEqual(len(pol), len(set(pol)))
        self.assertEqual(set(pol), set(sp.loc[sp.role_f0 == "train", "track_id"]))
        for j in jobs:
            for part in j["infer"].values():
                self.assertFalse(set(j["train"]) & set(part))


class TestOpenLaneV2(unittest.TestCase):
    def _build_fixture(self, root: Path) -> Path:
        W, H = 64, 48
        # 6 segments (3 train, 3 val); each has 1 red track + 1 green track => 6 tracks/class
        for seg_idx in range(6):
            sp = "train" if seg_idx < 3 else "val"
            seg = f"seg_{seg_idx:03d}"
            img_dir = root / sp / seg / "image" / "CAM_FRONT"
            info_dir = root / sp / seg / "info"
            img_dir.mkdir(parents=True, exist_ok=True)
            info_dir.mkdir(parents=True, exist_ok=True)
            for t in range(6):
                ts = 1_000_000_000 + t * 500_000
                stem = str(ts)
                im = Image.new("RGB", (W, H), (20 * t, 40, 180))
                im.save(img_dir / f"{stem}.jpg")
                tes = [
                    {"id": "tl_red", "category": 1, "attribute": 1,
                     "points": [[4.0, 4.0], [20.0 + 2 * t, 20.0 + 2 * t]]},
                    {"id": "tl_green", "category": 1, "attribute": 2,
                     "points": [[36.0, 6.0], [W + 0.5, 24.0]]},  # out-of-bounds x2
                    {"id": "tl_unk", "category": 1, "attribute": 0,
                     "points": [[10.0, 26.0], [22.0, 38.0]]},
                ]
                if seg_idx == 0:
                    # state-changing track must be dropped completely
                    tes.append({"id": "tl_flip", "category": 1, "attribute": 1 if t < 3 else 2,
                                "points": [[24.0, 24.0], [34.0, 34.0]]})
                payload = {
                    "segment_id": seg,
                    "timestamp": ts,
                    "pose": {"translation": [5.0 * t, 0.0, 0.0]},
                    "annotation": {"traffic_element": tes},
                }
                (info_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")

        zp = root.parent / "openlane-v2-b-front.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(root).as_posix())
        return zp

    def test_dir_and_zip_load_and_cache_identically(self):
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "commit" / "openlane_v2.yaml"
        cfg = run.load_config(str(cfg_path))
        self.assertEqual(cfg["dataset"], "openlane_v2")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "raw"
            zp = self._build_fixture(data_dir)

            df_dir = sequences.build_frames("openlane_v2", data_dir, cfg)
            df_zip = sequences.build_frames("openlane_v2", zp, cfg)

            self.assertEqual(len(df_dir), 72)  # 12 valid tracks * 6 frames
            self.assertEqual(set(df_dir["class_name"]), {"red", "green"})
            self.assertTrue((df_dir["x2"] <= 64.0).all())
            self.assertTrue(df_dir.loc[df_dir["t"] == 0, "speed"].isna().all())
            np.testing.assert_allclose(df_dir.loc[df_dir["t"] > 0, "speed"].to_numpy(), 10.0)

            cmp_cols = [c for c in df_dir.columns if c != "path"]
            pd.testing.assert_frame_equal(df_dir[cmp_cols], df_zip[cmp_cols])

            out_dir = tmp_dir / "out_dir"
            out_zip = tmp_dir / "out_zip"
            c_dir = cache.build_cache(df_dir, cfg, out_dir, workers=1)
            c_zip = cache.build_cache(df_zip, cfg, out_zip, workers=1)

            self.assertTrue((out_dir / "crop_preview.png").is_file())
            self.assertTrue((out_zip / "crop_preview.png").is_file())
            np.testing.assert_array_equal(np.load(c_dir), np.load(c_zip))


class TestTrackModelAndRealized(unittest.TestCase):
    def test_prefix_pooling_is_causal(self):
        import torch
        from commit.track_model import TrackModel

        cfg = {"backbone_overrides": {"resnet18": {"size": 32}}}
        m = TrackModel("resnet18", 5, cfg, pretrained=False).eval()
        torch.nn.init.normal_(m.score[2].weight)            # non-trivial attention
        f = torch.randn(2, 7, m.frame_head.in_features)
        mask = torch.ones(2, 7)
        mask[1, 5:] = 0
        _, a = m.forward_tracks(f, mask)
        f2 = f.clone()
        f2[:, 4:] += 5 * torch.randn_like(f2[:, 4:])
        _, b = m.forward_tracks(f2, mask)
        self.assertTrue(torch.allclose(a[:, :4], b[:, :4], atol=1e-5))
        self.assertFalse(torch.allclose(a[0, 4:], b[0, 4:], atol=1e-3))

    def test_realized_sweep_and_bootstrap(self):
        from commit import realized

        tr, te = _fake_steps(60, seed=3), _fake_steps(40, seed=4)
        store = {}
        for f in range(3):
            for pol in ("fixed", "confidence", "cn"):
                store[("bb", 17, f, pol)] = realized.sweep(tr, te, pol, 17)
        summ, pac = realized.summary(store, [2.0, 4.0])
        self.assertEqual(set(summ.policy), {"fixed", "confidence", "cn"})
        self.assertTrue((summ.rc_auc > 0).all())
        r = realized.bootstrap(store, ("bb", "cn"), ("bb", "cn"), n_boot=50)
        self.assertAlmostEqual(r["d_rc_auc"], 0.0)
        fx = pac[(pac.policy == "fixed") & (pac.budget == 2.0)].iloc[0]
        self.assertLessEqual(fx.static_calls, 2.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
