import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.fourrooms.policies import N_STATE, Policy, VersatileCritic, cvi_target, load_policy
from experiments.fourrooms.train_policy import checkpoint, collect, conditions, teachers, input_identity, train_bc
from experiments.fourrooms.world import Case, sample_geometry


class PolicyTests(unittest.TestCase):
    def test_budget_interpolation_split(self):
        self.assertEqual([b for _, b in conditions("A2", 8)], [0, 2, 4, 6, 8])
        with self.assertRaises(ValueError):
            conditions("A2", 7)

    def test_discrete_tilt_matches_binding_cost(self):
        prior = np.full((2, 3), 1 / 3)
        rewards = np.array([[0., 1., 0.]] * 2)
        costs = np.array([[0., 2., 0.]] * 2)
        tight, feasible = cvi_target(prior, rewards, costs, .5, kappa=.6)
        self.assertTrue(feasible)
        np.testing.assert_allclose(tight[:,1], .25, atol=2e-5)
        loose, feasible = cvi_target(prior, rewards, costs, 2., kappa=.6)
        self.assertTrue(feasible)
        self.assertGreater(loose[:,1].mean(), tight[:,1].mean())
        kl = (loose * (np.log(loose) - np.log(prior))).sum(1).mean()
        self.assertAlmostEqual(kl, .6, places=4)
        least_cost, feasible = cvi_target(prior, rewards, costs + 1, 0., kappa=.6)
        self.assertFalse(feasible)
        self.assertLess(least_cost[:,1].max(), 1e-6)

    def test_threshold_factor_and_actor_reload(self):
        critic = VersatileCritic(8)
        state = torch.ones(2, N_STATE)
        context = torch.tensor([[0., 0., 0.], [0., 0., 1.]])
        values = critic(state, context)
        self.assertEqual(tuple(values.shape), (2, 3))
        self.assertFalse(torch.equal(values[0], values[1]))
        for method in ("ccpo", "bc"):
            actor = Policy(method, 8)
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "policy.pt"
                torch.save(checkpoint(actor, {}), dest)
                torch.testing.assert_close(load_policy(dest)(state, context), actor(state, context))

    def test_teacher_cache_checks_content_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            args = SimpleNamespace(out=folder, manifest=folder, method="bc", seed=0,
                                   variant="A1", max_budget=2, dynamics=folder/"dynamics.pt")
            for file in ["index.json", "train-A1.jsonl", "tune-A1.jsonl", "dynamics.pt"]:
                (folder/file).write_text("initial")
            first = input_identity(args)
            args.dynamics.write_text("changed")
            args.input_hashes = input_identity(args)
            self.assertNotEqual(first["teacher_model"], args.input_hashes["teacher_model"])
            np.savez(folder/"teacher.npz", identity='{"inputs": {}}')
            with patch("experiments.fourrooms.train_policy.load_model"):
                with self.assertRaisesRegex(ValueError, "stale BC teacher"):
                    train_bc(args, None, [], [], {}, "cpu")

    def test_real_terminal_rollout_has_zero_continuation(self):
        case = Case(19, sample_geometry(19), (2, 2, 0), (3, 2), horizon=1)
        class Forward:
            max_budget = 2

            def choose(self, *args, **kwargs):
                return 2
        rows, counts = collect([case], Forward(), [0, 2], np.random.default_rng(0), 2, 1, 0)
        self.assertEqual(counts[0]["goal_count"], 2)
        np.testing.assert_array_equal(rows[4], np.ones(4))  # one action ending in NW
        np.testing.assert_allclose(rows[3], .1)  # 1 - 0.9 * (1 / horizon)

    def test_clone_uses_supplied_model_and_supplies_abstain_labels(self):
        case = Case(19, sample_geometry(19), (2, 2, 0), (3, 2), horizon=3)
        class Frozen:
            def successor(self, geom, pose, action):
                return pose  # deliberate model error, even the adjacent goal is unreachable
        _, _, labels, counters = teachers([case], Frozen(), "A1", 0, 0, extras=0)
        np.testing.assert_array_equal(labels, np.full(4, 3))
        self.assertGreater(counters["teacher_model_predictions"], 0)


if __name__ == "__main__":
    unittest.main()
