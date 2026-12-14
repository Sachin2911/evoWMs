"""Regression tests for the case where braking parameters never affect actions."""

import unittest
from types import SimpleNamespace
import numpy as np


class PairTest(unittest.TestCase):
    def test_same_approach_only(self):
        from experiments.navigation.mechanism import contrasts

        actions = np.zeros((24, 4, 2))
        panel = SimpleNamespace(
            peak=np.ones(24),
            goal=np.ones(24, dtype=bool),
            actions=actions,
            steps=np.full(24, 40),
            states=np.zeros((24, 41, 4)),
        )
        task = SimpleNamespace(
            panel=panel, side=1, placement=0, maze=SimpleNamespace(routes=np.zeros((2, 7, 2)))
        )
        bank = SimpleNamespace(tasks=[task], risk=np.zeros((1, 24)))
        pool = SimpleNamespace(choices=np.array([[14], [15], [2], [3]]), estimates=np.ones(4))
        self.assertEqual(contrasts(bank, pool), ([], []))
        actions[2, 1] = 1.0
        self.assertEqual(contrasts(bank, pool), ([], []))
        actions[14, 1] = 1.0
        controlled, existing = contrasts(bank, pool)
        self.assertEqual(len(controlled), 1)
        self.assertEqual(existing[0][4:6], (14, 15))
        self.assertEqual(existing[0][0], 0)
        task.placement = 1
        self.assertEqual(contrasts(bank, pool), ([], []))

    def test_paired_charges_and_reversal(self):
        from experiments.navigation.mechanism import paired

        actions = np.zeros((24, 4, 2))
        actions[2, 1] = 1.0
        panel = SimpleNamespace(
            peak=np.ones(24),
            goal=np.ones(24, dtype=bool),
            actions=actions,
            steps=np.full(24, 40),
            states=np.zeros((24, 41, 4)),
        )
        tape = []
        task = SimpleNamespace(
            panel=panel,
            side=0,
            placement=0,
            key=(19, 0, 0),
            maze=SimpleNamespace(routes=np.zeros((2, 7, 2))),
            executions={},
        )

        def observe(j, p):
            tape.append((j, p))
            task.executions[p] = (SimpleNamespace(actions=actions[p]), 0.0, 0.0)
            return float(p == 3), dict(violation=p == 2)

        bank = SimpleNamespace(
            tasks=[task],
            risk=np.zeros((1, 24)),
            pred=np.zeros((1, 24)),
            row=np.arange(1),
            observed=observe,
        )
        bank.pred[0, 2] = 1.0
        pool = SimpleNamespace(choices=np.array([[2], [3]]), estimates=np.array([1.0, 0.0]))
        result = paired(bank, pool)
        self.assertEqual(result["budget"], 4)
        self.assertEqual(tape, [(0, 2), (0, 3)] * 2)
        self.assertEqual(result["in_pool"]["pool_after"], 1)
        self.assertEqual(result["in_pool"]["first_distinct_action"], 1)
        self.assertTrue(result["controlled"][0]["flip"])

    def test_invalid_jobs_fail_before_launch(self):
        from experiments.navigation.matrix import main

        for args in ([], ["--supplement"], ["gap-0", "gap-0"], ["broad-1", "bad-2"], ["sim-01"]):
            with self.assertRaises(ValueError):
                main(args)
