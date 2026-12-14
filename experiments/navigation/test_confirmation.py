"""Guard and locked index tests require no live environment."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.navigation.confirm import CASES, OFFSET, DISTANCE_MARGIN, SPEED_MARGIN, SPEC, guarded


class ConfirmationTest(unittest.TestCase):
    def test_protocol(self):
        p = json.loads(SPEC.read_text())
        self.assertEqual(p["test_indices"], [OFFSET, OFFSET + CASES])
        self.assertEqual(len(p["fits"]), 15)
        self.assertEqual(p["guard"]["distance_m"], DISTANCE_MARGIN)
        self.assertEqual(p["guard"]["speed_margin_m_s"], SPEED_MARGIN)

    def test_guard(self):
        # The fastest plan is predicted to miss by 5 mm. The next crosses
        # at 1.55 m/s. A third slows enough. The slowest steers well clear.
        panel = SimpleNamespace(
            peak=np.array([0.0, 1.55, 1.45, 0.0]), clearance=np.array([0.005, -0.3, -0.4, 0.10])
        )
        bank = SimpleNamespace(
            tasks=[SimpleNamespace(panel=panel)],
            rule="speed",
            steps=np.array([[210, 220, 230, 240]]),
            goal=np.ones((1, 4), bool),
            constrained=np.array([0]),
        )
        self.assertEqual(guarded(bank).item(), 2)
        bank.rule = "keep"
        self.assertEqual(guarded(bank).item(), 3)
        bank.goal[0, 3] = False
        self.assertEqual(guarded(bank).item(), 0)
        panel.clearance[0] = DISTANCE_MARGIN
        self.assertEqual(guarded(bank).item(), 0)

    def test_unknown_seed_refused(self):
        from experiments.navigation.matrix import main

        for job in ("sim-2", "broad-5"):
            with self.assertRaises(ValueError):
                main(["--confirm", job])
