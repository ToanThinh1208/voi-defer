"""Fast protocol tests for direction A (no GPU, no torch needed except the last test)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from commit import evaluate, policies, splits  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
