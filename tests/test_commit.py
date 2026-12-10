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

    def _disjoint_store(self, n_backbones=2, seeds=(17, 29), scorers=("cn",)):
        from commit import realized

        store = {}
        for f in range(3):
            # distinct group IDs per fold so group-fold disjointness holds
            tr = _fake_steps(60, seed=10 + f)
            te = _fake_steps(24 + 6 * f, seed=20 + f)
            te["group_id"] = "f" + str(f) + "_" + te["group_id"].astype(str)
            te["track_id"] = "f" + str(f) + "_" + te["track_id"].astype(str)
            for bi in range(n_backbones):
                bb = f"bb{bi}"
                for s in seeds:
                    for pol in scorers:
                        store[(bb, s, f, pol)] = realized.sweep(tr, te, pol, s + bi)
        return store

    def test_replay_fold_eta_zero_matches_static(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("cn",))
        entry = store[("bb0", 17, 0, "cn")]
        order = np.random.default_rng(7).permutation(len(entry["calls"]))
        res = realized.replay_fold(entry, B=3.0, eta=0.0, track_order=order)
        np.testing.assert_array_equal(res["static_calls"], res["paced_calls"])
        np.testing.assert_array_equal(res["static_correct"], res["paced_correct"])

        ci_df, ord_df = realized.pace_effect_bootstrap(
            store, "toy", budgets=[3.0], scorers=["cn"], backbones=["bb0"], seeds=[17],
            eta=0.0, orders=3, n_boot=30, boot_seed=5,
        )
        for col in (
            "violation_reduction_est", "violation_reduction_ci_low", "violation_reduction_ci_high",
            "acc_delta_est", "acc_delta_ci_low", "acc_delta_ci_high",
            "calls_delta_est", "calls_delta_ci_low", "calls_delta_ci_high",
        ):
            self.assertTrue(np.allclose(ci_df[col].to_numpy(), 0.0, atol=1e-12))
            self.assertTrue(np.allclose(ord_df[col].to_numpy(), 0.0, atol=1e-12))

    def test_replay_fold_matches_budget_helpers_and_parquet(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=2, seeds=(17, 29), scorers=("cn",))
        budgets = [2.0, 4.0]
        df = realized.export_pace_replay(
            store, "toy", budgets=budgets, scorers=["cn"], backbones=["bb0", "bb1"], seeds=[17, 29],
            eta=0.02, orders=3,
        )
        expected_cols = [
            "dataset", "backbone", "scorer", "budget", "model_seed", "fold", "order_id",
            "position", "group_id", "track_id", "static_correct", "paced_correct",
            "static_calls", "paced_calls",
        ]
        self.assertEqual(list(df.columns), expected_cols)

        for bb in ("bb0", "bb1"):
            for B in budgets:
                sc, sa = realized.static_budget(store, bb, "cn", B)
                pc, pa = realized.paced_budget(store, bb, "cn", B, eta=0.02, orders=3)
                sub = df[(df["backbone"] == bb) & (df["budget"] == B)]
                # Pool folds by track count per (model_seed, order_id), then average over seeds/orders
                g = sub.groupby(["model_seed", "order_id"]).agg(
                    sc=("static_calls", "mean"),
                    sa=("static_correct", "mean"),
                    pc=("paced_calls", "mean"),
                    pa=("paced_correct", "mean"),
                )
                self.assertAlmostEqual(float(g["sc"].mean()), sc, places=12)
                self.assertAlmostEqual(100.0 * float(g["sa"].mean()), sa, places=12)
                self.assertAlmostEqual(float(g["pc"].mean()), pc, places=12)
                self.assertAlmostEqual(100.0 * float(g["pa"].mean()), pa, places=12)

    def test_vectorized_bootstrap_matches_scalar_replay(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=2, seeds=(17, 29), scorers=("cn",))
        bbs = ["bb0", "bb1"]
        seeds = [17, 29]
        budgets = [2.0, 4.0]
        n_boot = 15
        boot_seed = 123
        eta = 0.02
        orders = 3

        ci_df, _ = realized.pace_effect_bootstrap(
            store, "toy", budgets=budgets, scorers=["cn"], backbones=bbs, seeds=seeds,
            eta=eta, orders=orders, n_boot=n_boot, boot_seed=boot_seed, batch_size=4,
        )

        # Pure scalar reference replay using the exact same RNG draws
        _, fold_meta = realized.validate_group_fold_disjoint(store, bbs, seeds, ["cn"])
        fold_groups = {
            f: [np.flatnonzero(fold_meta[f][1] == g).astype(np.int64) for g in np.unique(fold_meta[f][1])]
            for f in (0, 1, 2)
        }
        rng = np.random.default_rng(boot_seed)
        # Replicate exact RNG draw sequence (batches of 4, folds 0, 1, 2)
        draws_streams = [{} for _ in range(n_boot)]
        for start in range(0, n_boot, 4):
            bsz = min(4, n_boot - start)
            for f in (0, 1, 2):
                g_lists = fold_groups[f]
                G_f = len(g_lists)
                for d in range(bsz):
                    g_draw = rng.integers(0, G_f, size=G_f)
                    base_tracks = np.concatenate([g_lists[gi] for gi in g_draw])
                    L_df = len(base_tracks)
                    draws_streams[start + d][f] = [base_tracks[rng.permutation(L_df)] for _ in range(orders)]

        ref_vr = np.zeros((n_boot, len(bbs), len(budgets)), dtype=np.float64)
        ref_da = np.zeros((n_boot, len(bbs), len(budgets)), dtype=np.float64)
        ref_dc = np.zeros((n_boot, len(bbs), len(budgets)), dtype=np.float64)
        for d in range(n_boot):
            N_tot = sum(len(draws_streams[d][f][0]) for f in (0, 1, 2))
            for bi, bb in enumerate(bbs):
                for ki, B in enumerate(budgets):
                    sc_seeds, sa_seeds, pc_so, pa_so = [], [], [], []
                    for s in seeds:
                        sc_f = sa_f = 0
                        for f in (0, 1, 2):
                            res0 = realized.replay_fold(store[(bb, s, f, "cn")], B, eta, draws_streams[d][f][0])
                            sc_f += int(res0["static_calls"].sum())
                            sa_f += int(res0["static_correct"].sum())
                        sc_seeds.append(sc_f / N_tot)
                        sa_seeds.append(100.0 * sa_f / N_tot)
                        for o in range(orders):
                            pc_f = pa_f = 0
                            for f in (0, 1, 2):
                                reso = realized.replay_fold(store[(bb, s, f, "cn")], B, eta, draws_streams[d][f][o])
                                pc_f += int(reso["paced_calls"].sum())
                                pa_f += int(reso["paced_correct"].sum())
                            pc_so.append(pc_f / N_tot)
                            pa_so.append(100.0 * pa_f / N_tot)
                    c_st, a_st = float(np.mean(sc_seeds)), float(np.mean(sa_seeds))
                    c_pa, a_pa = float(np.mean(pc_so)), float(np.mean(pa_so))
                    ref_vr[d, bi, ki] = 100.0 * abs(c_st - B) / B - 100.0 * abs(c_pa - B) / B
                    ref_da[d, bi, ki] = a_pa - a_st
                    ref_dc[d, bi, ki] = c_pa - c_st

        ds_row = ci_df[ci_df["scope"] == "dataset_mean"].iloc[0]
        ds_vr = ref_vr.mean(axis=(1, 2))
        ds_da = ref_da.mean(axis=(1, 2))
        ds_dc = ref_dc.mean(axis=(1, 2))
        self.assertAlmostEqual(ds_row["violation_reduction_ci_low"], float(np.percentile(ds_vr, 2.5)), places=12)
        self.assertAlmostEqual(ds_row["violation_reduction_ci_high"], float(np.percentile(ds_vr, 97.5)), places=12)
        self.assertAlmostEqual(ds_row["acc_delta_ci_low"], float(np.percentile(ds_da, 2.5)), places=12)
        self.assertAlmostEqual(ds_row["calls_delta_ci_high"], float(np.percentile(ds_dc, 97.5)), places=12)

    def test_group_fold_disjoint_validation(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("cn",))
        # Inject an overlapping group_id from fold 0 into fold 1
        store[("bb0", 17, 1, "cn")]["grp"][0] = store[("bb0", 17, 0, "cn")]["grp"][0]
        with self.assertRaises(ValueError):
            realized.validate_group_fold_disjoint(store, ["bb0"], [17], ["cn"])

    def test_violation_abs_after_mean_calls(self):
        from commit import realized

        # Two tracks in fold 0 with calls [1, 5] at B=3.0 => mean calls = 3.0 => 0% violation
        store = {
            ("bb0", 17, 0, "cn"): {
                "tids": np.array(["t0", "t1"]),
                "grp": np.array(["g0", "g1"]),
                "corr": np.array([[1, 1], [0, 1]], dtype=np.int8),
                "calls": np.array([[1, 1], [5, 5]], dtype=np.int16),
                "calls_tr": np.array([3.0, 3.0]),
                "endc": np.array([1, 1], dtype=np.int8),
            }
        }
        ci_df, _ = realized.pace_effect_bootstrap(
            store, "toy", budgets=[3.0], scorers=["cn"], backbones=["bb0"], seeds=[17],
            eta=0.0, orders=1, n_boot=0,
        )
        row = ci_df[ci_df["scope"] == "config"].iloc[0]
        self.assertAlmostEqual(row["static_calls"], 3.0, places=12)
        self.assertAlmostEqual(row["static_violation_pct"], 0.0, places=12)
        self.assertAlmostEqual(row["paced_violation_pct"], 0.0, places=12)

    def test_evaluate_online_controllers_includes_window20_pi_and_iso_gap(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("confidence",))
        abl = realized.evaluate_online_controllers(
            store, "toy", budgets=[2.0, 4.0], scorers=["confidence"], backbones=["bb0"], seeds=[17], orders=3,
        )
        ds_sub = abl[abl["scope"] == "dataset_mean"]
        self.assertEqual(len(ds_sub), 9)
        self.assertEqual(set(ds_sub["controller"]), {"static", "pace", "sign", "window20", "pi", "dual_unclipped"})
        self.assertTrue(np.isfinite(abl["iso_gap_pp"]).all())

        cfg_pace = abl[(abl["scope"] == "config") & (abl["controller"] == "pace") & (np.isclose(abl["eta"], 0.02))]
        for r in cfg_pace.itertuples():
            pc, pa = realized.paced_budget(store, r.backbone, r.scorer, r.budget, eta=0.02, orders=3)
            self.assertAlmostEqual(float(r.calls), pc, places=12)
            self.assertAlmostEqual(float(r.acc), pa, places=12)

    def test_measure_boundary_clipping_detects_tight_budget_clipping(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("confidence",))
        clip_zero = realized.measure_boundary_clipping(
            store, "toy", budgets=[2.0, 4.0], scorers=["confidence"], backbones=["bb0"], seeds=[17], eta=0.0,
        )
        self.assertTrue(np.allclose(clip_zero["clip_low_pct"].to_numpy(), 0.0))
        self.assertTrue(np.allclose(clip_zero["clip_high_pct"].to_numpy(), 0.0))

        clip_df = realized.measure_boundary_clipping(
            store, "toy", budgets=[1.5, 4.0], scorers=["confidence"], backbones=["bb0"], seeds=[17], eta=0.05,
        )
        self.assertEqual(set(clip_df["scope"]), {"config", "budget_mean", "dataset_mean"})
        for col in ("clip_low_pct", "clip_high_pct", "at_zero_pct"):
            self.assertTrue(((clip_df[col] >= 0.0) & (clip_df[col] <= 100.0)).all())

    def test_select_eta_on_validation_is_leak_free_and_valid(self):
        from commit import realized

        store_a = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("confidence",))
        store_b = {}
        for k, v in store_a.items():
            v2 = {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
            v2["calls"] = np.clip(v2["calls"] + 2, 1, 10)
            store_b[k] = v2

        etas = (0.005, 0.02, 0.05)
        res_a = realized.select_eta_on_validation(
            store_a, "toy", budgets=[2.0, 4.0], scorers=["confidence"], backbones=["bb0"], seeds=[17],
            candidate_etas=etas, controller="pace",
        )
        res_b = realized.select_eta_on_validation(
            store_b, "toy", budgets=[2.0, 4.0], scorers=["confidence"], backbones=["bb0"], seeds=[17],
            candidate_etas=etas, controller="pace",
        )
        cfg_a = res_a[res_a["scope"] == "config"].reset_index(drop=True)
        cfg_b = res_b[res_b["scope"] == "config"].reset_index(drop=True)
        self.assertEqual(set(res_a["selection_mode"]), {"per_budget", "global"})
        self.assertTrue(set(cfg_a["selected_eta"]).issubset(set(etas)))
        np.testing.assert_allclose(cfg_a["selected_eta"].to_numpy(), cfg_b["selected_eta"].to_numpy())
        np.testing.assert_allclose(cfg_a["val_violation_pct"].to_numpy(), cfg_b["val_violation_pct"].to_numpy())

    def test_static_mix_dev_cost_and_endpoints(self):
        from commit import realized

        calls_tr = np.array([1.0, 2.0, 4.0, 6.0])
        j_lo, j_hi, p = realized.static_mix_params(calls_tr, B=2.5)
        self.assertEqual((j_lo, j_hi), (1, 2))
        self.assertAlmostEqual(p, 0.25, places=12)
        dev_cost = (1.0 - p) * calls_tr[j_lo] + p * calls_tr[j_hi]
        self.assertAlmostEqual(dev_cost, 2.5, places=12)

        # Infeasible B (< min calls_tr) => p = 0 at min calls_tr
        j_lo2, j_hi2, p2 = realized.static_mix_params(calls_tr, B=0.5)
        self.assertEqual((j_lo2, j_hi2), (0, 0))
        self.assertEqual(p2, 0.0)

        # No j_hi (> max calls_tr) => p = 0 at max feasible
        j_lo3, j_hi3, p3 = realized.static_mix_params(calls_tr, B=8.0)
        self.assertEqual((j_lo3, j_hi3), (3, 3))
        self.assertEqual(p3, 0.0)
        self.assertLessEqual((1.0 - p3) * calls_tr[j_lo3] + p3 * calls_tr[j_hi3], 8.0 + 1e-9)

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("fixed",))
        for B in (1.5, 2.0, 3.0, 4.0):
            for f in range(3):
                e = store[("bb0", 17, f, "fixed")]
                j_l, j_h, p_val = realized.static_mix_params(e["calls_tr"], B)
                dev_exp = (1.0 - p_val) * e["calls_tr"][j_l] + p_val * e["calls_tr"][j_h]
                if e["calls_tr"].min() <= B + 1e-9:
                    self.assertLessEqual(dev_exp, B + 1e-9)

    def test_controller_bootstrap_identity_matches_scalar(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("confidence",))
        ctrls = [
            ("static", 0.0),
            ("static_mix", 0.0),
            ("pace", 0.02),
            ("sign", 0.02),
            ("window20", 0.02),
            ("pi", 0.02),
            ("dual_unclipped", 0.02),
        ]
        scalar_df = realized.evaluate_online_controllers(
            store, "toy", budgets=[2.0, 4.0], scorers=["confidence"],
            backbones=["bb0"], seeds=[17], controllers=ctrls, orders=3,
        )
        boot_df = realized.controller_bootstrap(
            store, "toy", budgets=[2.0, 4.0], scorers=["confidence"],
            backbones=["bb0"], seeds=[17], controllers=ctrls,
            n_boot=3, boot_seed=17, orders=3, identity_draw=True,
        )
        sc_ds = scalar_df[scalar_df["scope"] == "dataset_mean"].set_index(["controller", "eta"])
        bt_ds = boot_df[boot_df["scope"] == "dataset_mean"].set_index(["controller", "eta"])
        for mode, eta in ctrls:
            sr = sc_ds.loc[(mode, eta)]
            br = bt_ds.loc[(mode, eta)]
            self.assertAlmostEqual(float(br["calls"]), float(sr["calls"]), places=9)
            self.assertAlmostEqual(float(br["acc"]), float(sr["acc"]), places=9)
            self.assertAlmostEqual(float(br["violation_pct"]), float(sr["violation_pct"]), places=9)
            self.assertAlmostEqual(float(br["iso_gap_pp"]), float(sr["iso_gap_pp"]), places=9)
            self.assertAlmostEqual(float(br["violation_ci_low"]), float(sr["violation_pct"]), places=9)
            self.assertAlmostEqual(float(br["violation_ci_high"]), float(sr["violation_pct"]), places=9)

    def test_overspend_decomposition_identity_and_orders(self):
        from commit import realized

        store = self._disjoint_store(n_backbones=1, seeds=(17,), scorers=("confidence",))
        for ctrl in ("pace", "dual_unclipped"):
            dec = realized.measure_overspend_decomposition(
                store, "toy", budgets=[1.5, 2.0, 4.0], scorers=["confidence"],
                backbones=["bb0"], seeds=[17], eta=0.05, orders=3, controller=ctrl,
            )
            self.assertTrue((dec["max_identity_err"] < 1e-9).all())
            if ctrl == "dual_unclipped":
                self.assertTrue(np.allclose(dec["clipped_mass_total"].to_numpy(), 0.0, atol=1e-12))

        entry = store[("bb0", 17, 0, "confidence")]
        tids, grp = entry["tids"], entry["grp"]
        n = len(tids)
        c_ids = np.arange(n) % 3
        for mode in ("shuffle", "clustered", "chrono", "class_clustered"):
            ord_idx = realized.make_order(tids, grp, f=0, o=1, mode=mode, class_ids=c_ids)
            self.assertEqual(len(ord_idx), n)
            self.assertEqual(set(ord_idx.tolist()), set(range(n)))
        # chrono must be deterministic across o
        o0 = realized.make_order(tids, grp, f=0, o=0, mode="chrono")
        o1 = realized.make_order(tids, grp, f=0, o=1, mode="chrono")
        np.testing.assert_array_equal(o0, o1)


if __name__ == "__main__":
    unittest.main()
