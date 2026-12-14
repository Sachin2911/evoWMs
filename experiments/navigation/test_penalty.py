"""Offline checks for matched sampling and transfer of the original encoding."""

import unittest
import numpy as np

from experiments.navigation.penalty import CASES, OFFSET, METHODS, RANGES, weights


class PenaltyTests(unittest.TestCase):
    def test_existing_search_is_unchanged(self):
        draws = np.random.default_rng(6).normal(size=(100, 3)) * 6
        for x in draws:
            np.testing.assert_array_equal(weights(x), np.abs(x).clip(0, 4) * [1.0, 0.25, 3.0])

    def test_support_and_scale(self):
        for name in RANGES:
            np.testing.assert_array_equal(weights(np.zeros(3), name), np.zeros(3))
            np.testing.assert_array_equal(weights([-6, 5, -2], name)[:2], [4, 1])
        self.assertEqual(weights([0, 0, -2], "rescaled")[2], 50.5)
        self.assertEqual(weights([0, 0, 5], "lifted")[2], 15.0)
        self.assertEqual(weights([0, 0, -100], "lifted")[2], 101.0)
        self.assertEqual(weights([0, 0, 5], "original")[2], 12.0)

    def test_no_reused_test_maps(self):
        from experiments.navigation.confirm import OFFSET as start, CASES as count

        self.assertEqual(OFFSET, start + count)
        self.assertEqual(CASES, 100)
        self.assertEqual(len(set(METHODS)), 9)


class WorkerIntegration(unittest.TestCase):
    def test_all_methods_on_one_non_test_case(self):
        from experiments.navigation.common import layouts
        from experiments.navigation.grid import collect, evaluate, Graph, search
        from experiments.navigation.penalty import BUDGETS, label

        # The actual categorical learner has an independent qualification gate
        # in the worker. Here use labels collected from a training map to test
        # the extra method names, search interfaces and route execution.
        model, _ = collect(layouts("train", 1))
        graph = Graph(layouts("adaptation", 1)[0], model)
        selected = {}
        for b in BUDGETS:
            for setting in RANGES:
                first = search([graph], b, 0, "random", 16, setting=setting)
                second = search([graph], b, 0, "cma", 16, setting=setting)
                np.testing.assert_array_equal(first["weights"], second["weights"])
                for method, search_result in (("random", first), ("cma", second)):
                    selected[label(method, setting), b] = search_result["weights"]
        case = layouts("qualification", 1)[0]
        rows = list(evaluate(case, model, selected, 0, methods=METHODS))
        self.assertEqual(len(rows), len(METHODS) * 6 * 2)
        self.assertTrue(
            all(r["safe"] or r["oracle"] is None for r in rows if r["method"] == "constrained")
        )
