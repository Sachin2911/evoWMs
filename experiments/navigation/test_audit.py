"""Offline evidence tests. Run on the control machine with the reporting extras."""

import unittest

try:
    import pandas as pd
except ImportError:
    pd = None


@unittest.skipIf(pd is None, "reporting extras unavailable")
class EvidenceTests(unittest.TestCase):
    def test_search_tie_can_hide_disagreements_on_one_layout(self):
        from experiments.navigation.comparisons import search_overlap

        rows = []
        for case in [1, 2]:
            for seed in [0, 1]:
                for i, method in enumerate(("cma-6-64", "random-6-64")):
                    safe = seed == i if case == 1 else seed == 0
                    rows.append(
                        dict(
                            mode="broad",
                            rule="speed",
                            seed=seed,
                            case=case,
                            side=0,
                            placement=1,
                            method=method,
                            goal=True,
                            plan=i if case == 1 else 2,
                            safe=safe,
                            violation=not safe,
                        )
                    )
        df = pd.DataFrame(rows).sample(frac=1, random_state=7)
        row = search_overlap(df, repeats=100).iloc[0]
        self.assertEqual((row.cma_only_safe, row.random_only_safe, row.safe), (1, 1, 0))
        self.assertEqual((row.both_breached, row.both_safe, row.same_plan), (1, 1, 2))
        self.assertEqual((row.trials, row.discordant_layouts), (4, 1))
        with self.assertRaises(AssertionError):
            search_overlap(df.iloc[1:], repeats=100)

    def test_viewer_detects_swapped_trials_with_unchanged_totals(self):
        from experiments.navigation.validate import compare_records

        rows, encoded = [], []
        for case, outcome in [(12, True), (18, False)]:
            rows.append(
                dict(
                    budget=0,
                    condition="door",
                    case=case,
                    seed=1,
                    method="base",
                    safe=outcome,
                    violation=not outcome,
                    cost=int(not outcome),
                    steps=1,
                    abstain=False,
                    oracle=1 if outcome else None,
                )
            )
            item = dict(
                actions="2",
                path=[80, 84],
                hits=int(not outcome),
                safe=outcome,
                bad=not outcome,
                abstain=False,
            )
            encoded.append(
                dict(
                    case=case,
                    fit=1,
                    oracle=1 if outcome else None,
                    results={"base": item},
                )
            )
        panel = dict(grid=True, groups={"0/door": encoded})
        df = pd.DataFrame(rows)
        compare_records(df.iloc[::-1], panel)
        a, b = encoded
        a["results"], b["results"] = b["results"], a["results"]
        with self.assertRaises(AssertionError):
            compare_records(df, panel)

    def test_worker_test_logs_exclude_only_offline_extras(self):
        from experiments.navigation.ledger import check_test_log

        before = "Ran 11 tests in 0.1s\nOK\n"
        skip = "test_x (test_audit.EvidenceTests.test_x) ... skipped 'reporting extras unavailable'\n"
        last = "Ran 20 tests in 1s\nOK (skipped=1)\n"
        self.assertEqual(check_test_log(before + before), [11, 11])
        self.assertEqual(check_test_log(before + skip + last), [11, 19])
        for row in [
            "",
            skip.replace("test_audit", "test_navigation"),
            skip + "Traceback (most recent call last)",
        ]:
            with self.assertRaises(AssertionError):
                check_test_log(before + row + last)

    def test_preservation_counts_actions_separately_from_plan_switches(self):
        from experiments.navigation.preservation import paired

        sample = []
        for case in range(4):
            original = dict(
                mode="broad",
                rule="speed",
                case=case,
                side=0,
                placement=0,
                seed=1,
                method="base",
                safe=case != 3,
                regression=False,
                state_hash="a",
                plan=0,
                ticks=300,
            )
            sample.append(original)
            sample.append(
                dict(
                    original,
                    method="test",
                    plan=3 if case < 2 else 12,
                    state_hash="a" if case == 0 else "b",
                    ticks=300 if case == 0 else 303,
                    safe=case != 2,
                    regression=case == 2,
                )
            )
        data = pd.DataFrame(sample).sample(frac=1, random_state=2)
        row = paired(data, "point").set_index("method").loc["test"]
        self.assertEqual((row.originally_safe, row.regressions, row.identical), (3, 1, 1))
        self.assertEqual((row.changed_plan, row.changed_commands, row.rerouted), (3, 2, 1))
        self.assertEqual((row.extra_steps, row.longer), (3, 1))
        with self.assertRaises(AssertionError):
            paired(data[data.method != "base"], "point")

    def test_no_originally_safe_trials_is_a_count_of_zero(self):
        from experiments.navigation.preservation import paired

        base = dict(
            case=111,
            seed=0,
            budget=0,
            condition="both",
            steps=4,
            method="base",
            changed=False,
            safe=False,
            regression=False,
        )
        data = pd.DataFrame([base, dict(base, method="cma", steps=0, changed=True)])
        result = paired(data, "grid")
        self.assertEqual(len(result), 2)
        self.assertFalse(
            result[["originally_safe", "changed_commands", "identical", "extra_steps"]].any().any()
        )

    def test_camera_deltas_round_trip_and_detect_reordered_frames(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np

        from experiments.navigation.scenes import SIZE, record
        from experiments.navigation.capture_audit import restore

        frames = np.zeros((4, SIZE, SIZE, 3), dtype=np.uint8)
        frames[:, 70:100, :50] = [57, 112, 136]
        frames[1:3, 14:60, 40:80] = 200
        frames[3, 60:70, 80:110] = 255
        with TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "camera.npz"
            meta = record(path, iter(frames))
            np.testing.assert_array_equal(restore(folder, "camera", meta), frames)
            record(path, frames[[0, 1, 3, 2]])
            with self.assertRaises(AssertionError):
                restore(folder, "camera", meta)

    def test_charges_match_both_worker_and_provider_exit_status(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.navigation.validate import charges

        with TemporaryDirectory() as name, redirect_stdout(StringIO()):
            root = Path(name)
            job = dict(ticket="0123a", pod="abc", exit_code=0, stage="main")
            pd.DataFrame([dict(job, ceiling=0.50, estimated=0.48, omitted=0)]).to_csv(
                root / "runpod.csv", index=False
            )
            receipt = dict(
                job,
                state="EXITED",
                persistent_gb=0,
                estimated_usd=0.48,
                quoted_ceiling_usd=0.50,
                provider_usd=0.42,
            )
            pd.DataFrame([receipt]).to_csv(root / "provider.csv", index=False)
            charges(root)
            for field, replacement in [
                ("exit_code", 1),
                ("state", "RUNNING"),
                ("pod", "def"),
                ("persistent_gb", 1),
                ("stage", "diagnostic"),
                ("quoted_ceiling_usd", 1.0),
                ("provider_usd", -1.0),
                ("provider_usd", 21.0),
            ]:
                pd.DataFrame([dict(receipt, **{field: replacement})]).to_csv(
                    root / "provider.csv", index=False
                )
                with self.assertRaises(AssertionError):
                    charges(root)

    def test_paired_band_resamples_fits_and_layouts_together(self):
        from experiments.navigation.comparisons import simultaneous
        from experiments.navigation.audit import interval
        import numpy as np

        data = pd.DataFrame(
            [
                dict(mode="gap", rule="keep", method=method, seed=s, case=c, safe=success)
                for s in range(3)
                for c in range(6)
                for i in range(4)
                for method, success in [
                    ("cma-6-256", s != 1),
                    ("pool-random-5", c == 1),
                    ("pool-decision-5", c == 1 or s == 1),
                    ("pool-elite-5", c == 1 or s == 1),
                ]
            ]
        )
        result = simultaneous(data)
        targeted = result[result.family == "random"]
        self.assertEqual(len(targeted), 2)
        ordinary = interval(
            data[data.method == "pool-decision-5"],
            ["mode", "rule", "method"],
            ["safe"],
            data[data.method == "pool-random-5"],
        )
        for col in ["safe", "safe_lo", "safe_hi"]:
            np.testing.assert_allclose(targeted[col], ordinary[col].iloc[0], atol=1e-12)
        self.assertEqual(targeted.radius.nunique(), 1)
        with self.assertRaises(AssertionError):
            simultaneous(data.iloc[1:])

    def test_margin_diagnostics_keep_exact_boundaries_and_ties(self):
        from experiments.navigation.margin_audit import BUFFERS, select

        # A near miss, a tangent, two threshold ties, and a fast timeout.
        tests = {
            4: (True, 30, -0.2, 1.5),
            3: (True, 30, 0.025, 0.0),
            2: (True, 20, 0.0, 1.60),
            1: (True, 15, 0.024, 0.0),
            0: (False, 10, 0.2, 0.0),
        }
        expected = dict(guarded=3, constrained=1, distance=2, speed=1)
        for name, values in BUFFERS.items():
            self.assertEqual(select(tests, *values, 9), (expected[name], False))
        del tests[3]
        self.assertEqual(select(tests, *BUFFERS["guarded"], 9), (4, False))
        del tests[4]
        self.assertEqual(select(tests, *BUFFERS["guarded"], 9), (9, True))

    def test_sealed_choices_do_not_use_outcomes(self):
        import numpy as np
        from experiments.navigation.control import PLANS
        from experiments.navigation.replication import sealed_plans

        metrics = {
            str(i): dict(
                predicted_goal=True,
                predicted_steps=200 + i,
                predicted_clearance=0.2 if i else -0.1,
                predicted_peak=0.0 if i else 3.0,
                uncertainty=0.1,
            )
            for i in range(PLANS)
        }
        reg = dict(
            chosen={"m": ["a", 0], "n": ["b", 0]},
            pools={"a": {"params": [[0.0] * 6]}, "b": {"params": [[3.0, 0.1]]}},
        )
        for rule in ("speed", "keep"):
            forecasts = [dict(metrics=metrics)]
            before = sealed_plans(forecasts, rule, reg)
            self.assertEqual(int(before["m"][0]), 0)
            self.assertEqual(int(before["n"][0]), 1)
            self.assertEqual(int(before["guarded"][0]), 1)
            for i, entry in metrics.items():
                entry.update(goal=i == "0", ticks=300, hits=9, peak=4.0)
            after = sealed_plans(forecasts, rule, reg)
            self.assertEqual(set(before), set(after))
            for name in before:
                np.testing.assert_array_equal(after[name], before[name])
            for entry in metrics.values():
                for field in ("goal", "ticks", "hits", "peak"):
                    del entry[field]

    def test_conditional_failure_uses_only_safe_forecasts(self):
        import math
        from experiments.navigation.risk import conditional_bounds

        frame = pd.DataFrame(
            dict(
                mode=["gap"] * 3,
                rule=["speed"] * 3,
                method=["test"] * 3,
                seed=[0] * 3,
                case=[1, 1, 1],
                predicted_safe=[1, 0, 1],
                false_safe=[1, 0, 0],
            )
        )
        rate = conditional_bounds(frame, 100).iloc[0]
        self.assertEqual(rate.conditional_lo, 0.5)
        self.assertEqual(rate.conditional_hi, 0.5)
        empty = conditional_bounds(frame.assign(predicted_safe=0, false_safe=0), 100).iloc[0]
        self.assertTrue(math.isnan(empty.conditional_lo))
        self.assertEqual(empty.valid_draws, 0)

    def test_first_qualifying_budget_is_preserved_when_more_checks_hurt(self):
        from experiments.navigation.comparisons import BUDGETS, STRATEGIES, targets

        plans = ["cma-6-256"] + [
            f"{f}-{s}-{b}" for f in ("pool", "online") for s in STRATEGIES for b in BUDGETS
        ]
        frame = pd.DataFrame(
            dict(
                method=plans,
                rule="speed",
                mode="gap",
                goal=1.0,
                goal_lo=1.0,
                violation=0.0,
                violation_hi=[0.09 if name.endswith("-20") else 0.11 for name in plans],
                layouts=100,
            )
        )
        _, minimum = targets(frame)
        self.assertEqual(set(minimum.budget), {"20"})
        _, minimum = targets(frame.assign(violation_hi=0.09))
        self.assertEqual(set(minimum.budget), {"0"})
        _, minimum = targets(frame.assign(violation_hi=0.11))
        self.assertEqual(set(minimum.budget), {"unmet"})

    def test_incomplete_paired_layout_block_fails(self):
        from experiments.navigation.audit import interval

        df = pd.DataFrame(dict(seed=[0, 0, 1], case=[0, 1, 1], score=[1.0, 1.0, 0.0], method="x"))
        with self.assertRaises(AssertionError):
            interval(df, ["method"], ["score"], repeats=10)

    def test_unsafe_route_strict_ceiling(self):
        from experiments.navigation.audit import route_bound

        # One marked arrival. A rotation on its neighbour counts too.
        sample = dict(
            zone=[[1, 0]],
            poses=[[0, 0, 3], [0, 0, 0], [1, 0, 0], [2, 0, 0]],
            cost=1,
            budget=0,
            steps=3,
            oracle=21,
        )
        tie = route_bound(sample, [1, 0, 1])
        self.assertEqual(tie["near"], 2)
        self.assertEqual(tie["ceiling"], 21)
        self.assertFalse(tie["outside_range"])
        self.assertTrue(tie["selected_cannot_detour"])
        sample["oracle"] = 22
        self.assertTrue(route_bound(sample, [4, 1, 12])["outside_range"])

    def test_crossed_groups(self):
        from experiments.navigation.audit import interval

        g = pd.DataFrame(
            dict(seed=[0, 0, 1, 1], case=[0, 1, 0, 1], method=["x"] * 4, score=[0.0, 1.0, 1.0, 1.0])
        )
        result = interval(pd.concat([g, g]), ["method"], ["score"], repeats=200).iloc[0]
        self.assertEqual(result.score, 0.75)
        self.assertEqual(result.layouts, 2)
        self.assertEqual(result.seeds, 2)
        paired = interval(g, ["method"], ["score"], g, repeats=200).iloc[0]
        self.assertEqual(paired.score_hi, 0)
        self.assertEqual(paired.score_lo, 0)

    def test_order_ties(self):
        from experiments.navigation.audit import reversal

        self.assertEqual(reversal([1, 2, 3, 3], [1, 0, 2, 2]), dict(reversals=1, comparable=5, pairs=6))

    def test_perfect_bootstrap_stays_exactly_one(self):
        from experiments.navigation.audit import interval

        sample = pd.DataFrame(
            [
                dict(seed=seed, case=case, method="perfect", safe=1)
                for seed in range(5)
                for case in range(100)
            ]
        )
        row = interval(sample, ["method"], ["safe"], repeats=300).iloc[0]
        self.assertEqual((row.safe, row.safe_lo, row.safe_hi), (1, 1, 1))

    def test_conservative_target(self):
        from types import SimpleNamespace
        from experiments.navigation.tables import qualify

        row = SimpleNamespace(layouts=40, goal=1.0, goal_lo=1.0, violation_hi=0.0, violation=0.0)
        self.assertTrue(qualify(row))
        row.layouts = 10
        self.assertFalse(qualify(row))
        row.layouts = 40
        row.violation_hi = 0.12
        self.assertFalse(qualify(row))

    def test_discrimination(self):
        import math
        from experiments.navigation.signals import auc

        self.assertEqual(auc([True, False], [1, 1]), 0.5)
        self.assertEqual(auc([True, False], [1, 0]), 1.0)
        self.assertEqual(auc([True, False], [0, 1]), 0.0)
        self.assertTrue(math.isnan(auc([True], [1])))

    def test_reference_recovery(self):
        from experiments.navigation.comparisons import recovery

        frame = pd.DataFrame(
            dict(
                seed=[0] * 6,
                case=[1, 2] * 3,
                mode=["x"] * 6,
                rule=["test"] * 6,
                method=["base"] * 2 + ["direct"] * 2 + ["a"] * 2,
                safe=[0, 0, 1, 1, 1, 0],
            )
        )
        a = recovery(frame, 200).set_index("method")
        self.assertEqual(a.loc["a", "fraction"], 0.5)
        self.assertEqual(a.loc["base", "fraction_hi"], 0.0)
        self.assertEqual(a.loc["direct", "fraction_lo"], 1.0)
        self.assertEqual(a.loc["a", "valid_replicates"], 200)
