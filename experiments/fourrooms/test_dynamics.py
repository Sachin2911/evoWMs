"""Cluster checks for the model's coordinate frame, checkpoint and learned-model search."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from experiments.fourrooms.dynamics import CLASSES, FEATURES, SCHEMA, atomic_save, feature_code
from experiments.fourrooms.dynamics import infer_target, load_model, move, network
from experiments.fourrooms.planner import PoseGraph, plan
from experiments.fourrooms.qualify import room_events
from experiments.fourrooms.world import Case, Geometry


def exact(geom, pose, action):
    step = move(pose, action)
    return pose if geom.blocked(*step[:2]) else step


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.geometry = Geometry((
            "#########", "#.......#", "#.......#", "#.......#", "#.......#",
            "#.......#", "#.......#", "#.......#", "#########",
        ))
        self.case = Case(1, self.geometry, (1, 4, 0), (7, 4))

    def test_targets_and_ego_frame(self):
        for direction in range(4):
            pose = (3, 3, direction)
            for change in range(4):
                self.assertEqual(infer_target(pose, move(pose, change)), change)
        east_wall = feature_code(self.geometry, (7, 4, 0), 2)
        north_wall = feature_code(self.geometry, (4, 1, 3), 2)
        self.assertEqual(east_wall, north_wall)
        self.assertEqual(east_wall, 5)
        self.assertEqual(infer_target((7, 4, 0), exact(self.geometry, (7, 4, 0), 2)), 3)

    def test_checkpoint_roundtrip(self):
        torch.manual_seed(13)
        net = network()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            atomic_save(path, {"schema": SCHEMA, "features": list(FEATURES),
                               "classes": list(CLASSES), "weights": net.state_dict()})
            model = load_model(path)
            from experiments.fourrooms.dynamics import decode_features
            self.assertEqual(model.choices, net(decode_features()).argmax(1).tolist())

    def test_resume_after_early_stop_keeps_selected_checkpoint(self):
        from experiments.fourrooms.dynamics import fit
        train = self.case
        rows = list(self.geometry.walls)
        rows[1] = "##......#"
        tune = Case(2, Geometry(tuple(rows)), train.start, train.goal)
        counts = torch.zeros((48, 4), dtype=torch.int64)
        for code in range(48):
            counts[code, code % 4] += 1
        with tempfile.TemporaryDirectory() as folder, patch(
            "experiments.fourrooms.dynamics.collect", return_value=(counts, 4)
        ) as collect:
            original = fit([train], [tune], 3, folder, epochs=5, patience=0)
            restored = fit([train], [tune], 3, folder, epochs=5, patience=0)
            self.assertEqual(original, restored)
            self.assertEqual(collect.call_count, 2)

    def test_horizon_binding_weighted_detour(self):
        weights = [0.] * 16
        weights[5:7] = [4., 4.]
        graph = PoseGraph(self.geometry, exact)
        relaxed = plan(self.case, graph, weights=weights)
        tight = plan(self.case, graph, weights=weights, horizon=6)
        self.assertTrue(relaxed.reached and tight.reached)
        self.assertGreater(len(relaxed.actions), 6)
        self.assertLess(relaxed.cost, tight.cost)
        self.assertEqual(tight.actions, (2,) * 6)
        self.assertFalse(plan(self.case, graph, weights=weights, horizon=5).reached)

    def test_budget_after_mismatch(self):
        case = Case(2, self.geometry, (1, 2, 0), (2, 2), horizon=1)
        self.assertTrue(plan(case, exact, budget=1).reached)
        self.assertFalse(plan(case, exact, budget=0).reached)
        self.assertFalse(plan(case, exact, mask=(1, 0)).reached)
        self.assertFalse(plan(case, exact, budget=3, horizon=0).reached)
        self.assertTrue(plan(case, exact, start=(2, 2, 1), horizon=0).reached)

    def test_exposure_on_turns(self):
        poses = [(2, 4, 0), (2, 4, 3), (2, 3, 3), (2, 3, 2)]
        self.assertEqual(room_events(self.geometry, poses), {
            "NW": {"first": 2, "count": 2}, "SE": {"first": None, "count": 0}
        })


if __name__ == "__main__":
    unittest.main()
