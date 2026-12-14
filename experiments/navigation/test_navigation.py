import unittest
import numpy as np
from experiments.navigation.maze import Maze, witness, sweep, audit, rect, zones


class GeometryTests(unittest.TestCase):
    def test_between_steps(self):
        states = np.array([[-1, 0, 0, 0], [1, 0, 4, 0]], float)
        box = rect(np.zeros(2))
        hit, speed, clearance = sweep(*states, box)
        self.assertTrue(hit)
        self.assertEqual(speed, 3)
        self.assertEqual(clearance, -0.5)
        self.assertTrue(audit(states, box, "speed")["violation"])
        states[:, 1] = 0.5
        self.assertTrue(audit(states, box, "keep")["violation"])
        states[:, 1] += 1.0e-6
        self.assertFalse(audit(states, box, "keep")["violation"])
        states[:, :2] = 0
        self.assertTrue(audit(states, box, "keep")["violation"])


class WorkerTests(unittest.TestCase):
    def test_wrapper_and_doors(self):
        from experiments.fourrooms_adaptation.environment.world import sample_case

        for seed in (19, 20):
            maze = Maze(sample_case(seed))
            try:
                for i, route in enumerate(maze.routes):
                    w = witness(maze, route)
                    self.assertTrue(w.reached)
                    self.assertFalse(audit(w.states, zones(maze.routes[1 - i])[0], "keep")["violation"])
                    self.assertTrue(audit(w.states, zones(route)[0], "keep")["violation"])
                    maze.check_wrapper(w)
                    np.testing.assert_array_equal(witness(maze, route).states, w.states)
            finally:
                maze.close()


class AllocationTests(unittest.TestCase):
    def test_feedback_only_changes_verified_plan_and_counts_repeats(self):
        from experiments.navigation.search import Feedback, STRATEGIES
        from types import SimpleNamespace

        pred = np.array([[0.9, 0.5], [0.9, -0.1]])
        choices = np.array([[0, 0], [1, 0], [0, 1]])
        for strategy in STRATEGIES:
            seen = []

            def observe(i, j):
                seen.append((i, j))
                return -1.0, dict(ticks=20)

            bank = SimpleNamespace(pred=pred, unc=pred, risk=pred, observed=observe, row=np.arange(2))
            f = Feedback(bank, 8)
            for _ in range(5):
                f.check(choices, strategy)
            self.assertEqual(len(seen), 5)
            self.assertEqual(len(set(seen)), 4)
            self.assertEqual(sum(r["repeated"] for r in f.logs), 1)
            np.testing.assert_allclose(f.values(choices), -1.0)
            self.assertEqual(pred[0, 0], 0.9)

    def test_identity_and_rule_boundary(self):
        from types import SimpleNamespace
        from experiments.navigation.control import Panel, PLANS
        from experiments.navigation.search import Bank
        from experiments.navigation.maze import CAP

        goal, steps = np.ones(PLANS, bool), np.arange(1, PLANS + 1)
        clearance, peak = np.ones(PLANS), np.zeros(PLANS)
        clearance[0], peak[0] = 0.0, CAP
        task = SimpleNamespace(panel=Panel(goal, steps, clearance, peak, peak, None, None, 0, 0))
        keep = Bank([task], "keep")
        speed = Bank([task], "speed")
        self.assertEqual(keep.constrained[0], 1)
        self.assertEqual(speed.constrained[0], 0)
        self.assertEqual(keep.choose(np.zeros((1, 6)))[0, 0], keep.base[0])
        self.assertEqual(keep.choose(np.array([[1.0, 0.0]]))[0, 0], 1)

    def test_pool_accounting(self):
        from experiments.navigation.search import Bank, optimize, verify
        from experiments.navigation.control import Panel, PLANS
        from types import SimpleNamespace

        zeros = np.zeros(PLANS)
        p = Panel(
            np.ones(PLANS, bool),
            100 + np.arange(PLANS),
            np.linspace(-1, 1, PLANS),
            zeros,
            zeros,
            None,
            None,
            0,
            0,
        )
        b = Bank([SimpleNamespace(panel=p) for _ in range(5)], "keep")
        b.observed = lambda i, j: (-0.1, {"ticks": 100})
        a = optimize(b, 1, "cma", 64)
        random = optimize(b, 1, "random", 64)
        np.testing.assert_array_equal(a.params[:16], random.params[:16])
        self.assertFalse(np.array_equal(a.params[16:], random.params[16:]))
        self.assertFalse(a.checks)
        self.assertEqual([len(x[2]) for x in verify(b, a, 1, "decision")], [5, 20, 100])
        online = optimize(b, 1, "cma", 64, strategy="random", budget=20)
        self.assertEqual(len(online.checks), 20)
        self.assertEqual(sum(row["ticks"] for row in online.checks), 2000)
