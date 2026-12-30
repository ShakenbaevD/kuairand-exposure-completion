"""Small deterministic checks for the KuaiRand analysis. No private logs required."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from src import main, process_data, robustness

ROOT = Path(__file__).resolve().parents[1]


def config(name="config"):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def views(play, durations=None, random=None):
    n = len(play)
    return pd.DataFrame({
        "user_id": range(n), "play_time_ms": play,
        "duration_ms": durations if durations is not None else [1000] * n,
        "tab": [1] * n, "activity": [0] * n,
        "is_rand": random if random is not None else [0] * n,
    })


class DataTests(unittest.TestCase):
    def test_both_readers_use_file_assignment_and_preperiod_counts(self):
        # Deliberately invert the embedded flag. The study assigns exposure by file.
        with tempfile.TemporaryDirectory() as folder:
            cfg = config()
            for key, frame in [
                ("activity_log", pd.DataFrame({"user_id": [0, 0, 0]})),
                ("personalized_log", views([899, 900], random=[1, 1])),
                ("random_log", views([0, 1000], random=[0, 0])),
            ]:
                path = Path(folder) / f"{key}.csv"
                frame.to_csv(path, index=False)
                cfg["data"][key] = str(path)
            clean, _ = main.clean_and_prepare(main.load_data(cfg))
            metrics, _ = process_data.load_views(cfg)
        self.assertEqual(clean.exposure.tolist(), [1, 1, 0, 0])
        self.assertEqual(clean.activity.tolist(), [3, 0, 3, 0])
        np.testing.assert_allclose(clean.log_activity, [math.log(4), 0, math.log(4), 0])
        self.assertEqual(metrics.is_rand.tolist(), [0, 0, 1, 1])
        self.assertEqual(metrics.completed.tolist(), [0, 1, 0, 1])

    def test_invalid_and_missing_are_distinct_across_all_three_readers(self):
        raw = views([0, 3100, -1, 0, 80, None, 80, -1],
                    [1000, 2000, 10, 0, -1, 200, None, 0])
        raw.loc[7, "tab"] = np.nan
        clean, missing = main.clean_and_prepare(raw)
        self.assertEqual(missing, {"play_time_ms": 1/8, "duration_ms": 1/8, "tab": 1/8})
        self.assertEqual(clean.user_id.tolist(), [0, 1])
        self.assertEqual(robustness.clean(raw).user_id.tolist(), [0, 1])
        np.testing.assert_allclose(clean.watch_time_s, [0, 3.1])
        np.testing.assert_allclose(clean.log_duration, [0, math.log(2)])
        with patch.object(pd, "read_csv", side_effect=[raw.copy(), raw.copy()]):
            metrics, audit = process_data.load_views(config())
        self.assertEqual(metrics.user_id.tolist(), [0, 1, 0, 1])
        for row in audit.itertuples():
            self.assertEqual((row.n_raw, row.n_missing, row.n_invalid, row.n_clean), (8, 3, 3, 2))
            self.assertAlmostEqual(row.invalid_share_pct, 75)

    def test_completion_boundaries_replays_and_direction(self):
        frame = views([899, 900, 999, 1000, 1200, 0], random=[1, 0, 0, 0, 1, 1])
        clean, _ = main.clean_and_prepare(frame)
        # 90%: 3/3 personalized minus 1/3 random. 100%: 1/3 in both.
        self.assertAlmostEqual(main.describe(clean, 0.9)["delta_cr_pp"], 200/3)
        self.assertAlmostEqual(main.describe(clean, 1.0)["delta_cr_pp"], 0)
        self.assertAlmostEqual(main.describe(clean, 0.9)["delta_wt_s"], 0.8/3)

    def test_within_video_estimator_drops_only_constant_outcomes(self):
        df = pd.DataFrame({"video_id": [1, 1, 2, 2, 3, 3, 4],
                           "completed": [0, 0, 1, 1, 0, 1, 0]})
        kept, removed_groups, removed_rows = robustness.drop_constant_groups(
            df, "video_id", "completed")
        self.assertEqual(kept.video_id.tolist(), [3, 3])
        self.assertEqual((removed_groups, removed_rows), (3, 5))


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        # Exhaust all four ordered two-user draws. One user has more views.
        self.draws = Mock()
        self.draws.integers.return_value = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        self.df = pd.DataFrame({"user_id": [11, 11, 11, 22, 22, 22],
                                "is_rand": [0, 0, 1, 0, 1, 1],
                                "completed": [1, 1, 1, 0, 0, 0]})

    def test_rate_resamples_whole_users_and_weights_views(self):
        rates = process_data.cluster_boot_rates(self.df[self.df.is_rand == 0], self.draws, 4)
        np.testing.assert_allclose(rates, [100, 200/3, 200/3, 0])
        self.draws.integers.assert_called_once_with(0, 2, size=(4, 2))

    def test_difference_uses_one_paired_draw_for_both_arms(self):
        diff = process_data.paired_diff_boot(self.df, self.draws, 4)
        self.draws.integers.assert_called_once_with(0, 2, size=(4, 2))
        np.testing.assert_allclose(diff, [0, 100/3, 100/3, 0])

    def test_percentile_interval_and_seed_reproducibility(self):
        lo, hi = process_data._pct_ci(np.arange(101))
        np.testing.assert_allclose([lo, hi], [2.5, 97.5])
        a, b = [process_data.paired_diff_boot(self.df, np.random.default_rng(42), 100)
                for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.ptp(a), 0)


class ModelTests(unittest.TestCase):
    def test_balanced_design_has_known_odds_ratio_and_clustered_se(self):
        # In every covariate stratum the success rates are 3/4 and 1/4.
        # Each of 8 users contributes repeated observations to both arms.
        rows = []
        for activity, person, duration, tab, exposure in product(
                [0, 3], range(4), [1, 2], [0, 1], [0, 1]):
            success = person < (3 if exposure else 1)
            rows.append(dict(user_id=activity*4+person, exposure=exposure,
                             log_duration=math.log(duration), log_activity=math.log1p(activity),
                             tab=tab, duration_ms=duration*1000,
                             play_time_ms=duration*(900 if success else 899)))
        df = pd.DataFrame(rows)
        result = main.fit_model(df, 0.9)
        self.assertTrue(result["converged"])
        self.assertFalse(result["separation"])
        self.assertAlmostEqual(result["odds_ratio"], 9, places=6)
        # Each user's influence on log OR is +/-1/3. Apply the G and N corrections.
        se = math.sqrt((8/9) * (8/7) * (63/59))
        self.assertAlmostEqual(result["se"], se, places=6)
        np.testing.assert_allclose(result["or_ci95"],
                                   9*np.exp(norm.ppf([.025, .975])*se), rtol=1e-6)
        self.assertAlmostEqual(result["p_one_sided"], norm.sf(math.log(9)/se))

    def test_solver_matches_statsmodels_with_and_without_fixed_effects(self):
        self.assertTrue(robustness.self_test())


class DecisionTests(unittest.TestCase):
    def run_decision(self, *, n_random=1000, missing=0.01, p=.001,
                     converged=True, separated=False, second_beta=1.0, fail=False):
        # Isolate the real CLI decision path. Fit results are controlled so that
        # each failing condition can be tested separately, including exact cutoffs.
        cfg = config()
        model = dict(beta=1.0, odds_ratio=math.e, or_ci95=[1.1, 6.7], p_one_sided=p,
                     converged=converged, separation=separated)
        fits = [model, dict(model, beta=second_beta)]
        if fail:
            fits[1] = ValueError("deliberate failure of sensitivity fit")
        desc = {"group_n": {0: n_random, 1: 1000}}
        with tempfile.TemporaryDirectory() as folder:
            cfg["output"]["dir"] = folder
            path = Path(folder) / "test.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with (
                patch.object(sys, "argv", ["main.py", "--config", str(path)]),
                patch.object(main, "setup_logging"),
                patch.object(main, "load_data"),
                patch.object(main, "clean_and_prepare", return_value=(
                    object(), {"tab": missing, "play_time_ms": 0, "duration_ms": 0})),
                patch.object(main, "describe", return_value=desc),
                patch.object(main, "balance_report", return_value=0),
                patch.object(main, "fit_model", side_effect=fits) as fit,
            ):
                main.main()
            self.assertEqual([c.args[1] for c in fit.call_args_list], [0.9, 1.0])
            return json.loads((Path(folder) / "results_full.json").read_text(encoding="utf-8"))

    def test_inclusive_sample_size_and_missingness_limits(self):
        out = self.run_decision()
        self.assertTrue(all(out["guardrails"].values()))
        self.assertTrue(out["reject_h0"])

    def test_each_guardrail_can_veto_a_significant_result(self):
        cases = [
            ("min_obs_per_group", {"n_random": 999}),
            ("min_obs_per_group", {"n_random": 0}),
            ("missing_share", {"missing": .0101}),
            ("model_ok", {"converged": False}),
            ("model_ok", {"separated": True}),
            ("robustness_sign", {"second_beta": -1}),
            ("robustness_sign", {"fail": True}),
        ]
        for guard, options in cases:
            with self.subTest(**options):
                out = self.run_decision(**options)
                failed = [k for k, ok in out["guardrails"].items() if not ok]
                self.assertEqual(failed, [guard])
                self.assertFalse(out["reject_h0"])

    def test_alpha_is_strict(self):
        self.assertFalse(self.run_decision(p=.05)["reject_h0"])
        self.assertTrue(self.run_decision(p=.0499)["reject_h0"])

    def test_sample_cli_writes_expected_counts_and_no_positive_decision(self):
        # Real CSV ingestion, fitting, guardrails and JSON output. The exact
        # separation warning varies by statsmodels version and linear algebra backend.
        with tempfile.TemporaryDirectory() as folder:
            cfg = config("config_sample")
            cfg["data"] = {k: str(ROOT / v) for k, v in cfg["data"].items()}
            path = Path(folder) / "sample.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            subprocess.run([sys.executable, str(ROOT/"src/main.py"), "--config", str(path)],
                           cwd=folder, check=True, timeout=90)
            out = json.loads((Path(folder)/"outputs/results_sample.json").read_text(encoding="utf-8"))
        self.assertEqual(out["mode"], "sample")
        self.assertEqual(out["descriptive"]["group_n"], {"0": 8, "1": 10})
        self.assertAlmostEqual(out["descriptive"]["delta_cr_pp"], 12.5)
        self.assertAlmostEqual(out["descriptive"]["delta_wt_s"], 1.55)
        self.assertFalse(out["guardrails"]["model_ok"])
        # The program omits reject_h0 when the main fit fails completely.
        if "main_model" in out:
            self.assertIs(out["reject_h0"], False)
        else:
            self.assertNotIn("reject_h0", out)
