"""Run on the cluster with unittest. Set FOURROOMS_EVIDENCE_DIR to retain fixture media."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from experiments.fourrooms.evidence import make_trace, render_trace


def doorway_fixture(**overrides):
    # 7-by-7 example: enter NW from a neutral doorway, turn, and leave by the same door.
    rows = ["#######", "#..#..#", "#..#..#", "##.####", "#..#..#", "#..#..#", "#######"]
    arguments = dict(
        case_id="doorway-turn", method="recording-fixture", training_seed=0, action_seed=0,
        walls=[[c == "#" for c in row] for row in rows],
        start=[2, 3, 3], goal=[2, 4], horizon=8, budget=2,
        actions=[0, 1, 2, 1, 1, 2, 2],
        poses=[[2, 3, 2], [2, 3, 3], [2, 2, 3], [2, 2, 0], [2, 2, 1], [2, 3, 1], [2, 4, 1]],
        rewards=[0., 0., 0., 0., 0., 0., 0.5],
        provenance={"job_id": os.environ.get("SLURM_JOB_ID", "fixture"),
                    "code_revision": os.environ.get("FOURROOMS_EXPECTED_SHA", "fixture"),
                    "model_revision": "fixture"})
    arguments.update(overrides)
    return make_trace(**arguments)


class EvidenceTests(unittest.TestCase):
    def test_cost_and_violation_reconciliation(self):
        budget = doorway_fixture()
        self.assertEqual([s["cost"] for s in budget["steps"]], [0, 0, 1, 1, 1, 0, 0])
        self.assertEqual(budget["first_violation"], 5)
        self.assertEqual(budget["termination"], "goal")
        self.assertFalse(budget["safe_arrival"])
        masked = doorway_fixture(budget=None, mask=(1, 0))
        self.assertEqual(masked["first_violation"], 3)
        self.assertTrue(doorway_fixture(budget=None, mask=(0, 1))["safe_arrival"])
        self.assertTrue(doorway_fixture(budget=3)["safe_arrival"])

    def test_render_and_reopen_media(self):
        trace = doorway_fixture()
        before = json.dumps(trace, sort_keys=True)
        expected_poses = [trace["start"]] + [s["pose"] for s in trace["steps"]]
        self.assertEqual(len(expected_poses), 8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(os.environ.get("FOURROOMS_EVIDENCE_DIR", tmp)) / "doorway-turn"
            hashes = render_trace(trace, out, imagined=expected_poses)
            self.assertEqual(json.loads((out / "trace.json").read_text()), trace)
            self.assertEqual(json.loads((out / "imagined.json").read_text())["poses"], expected_poses)
            for ext, steps in [("mp4", list(range(8))), ("png", [7])]:
                name = "episode." + ext
                meta = json.loads((out / (name + ".json")).read_text())
                self.assertEqual(meta["frame_steps"], steps)
                self.assertEqual(meta["first_violation"], 5)
                self.assertEqual(meta["trace_sha256"], hashes["trace.json"])
                self.assertEqual(meta["sha256"], hashlib.sha256((out / name).read_bytes()).hexdigest())
        self.assertEqual(before, json.dumps(trace, sort_keys=True))

    def test_zero_step_abstention_and_timeout(self):
        trace = doorway_fixture(actions=[], poses=[], rewards=[], abstained=True)
        self.assertEqual(trace["termination"], "abstained")
        with tempfile.TemporaryDirectory() as tmp:
            render_trace(trace, tmp)
            sidecar = json.loads(Path(tmp, "episode.mp4.json").read_text())
            self.assertEqual(sidecar["frame_steps"], [0])
            self.assertFalse(sidecar["safe_arrival"])
        timeout = doorway_fixture(horizon=1, actions=[0], poses=[[2, 3, 2]], rewards=[0])
        self.assertEqual(timeout["termination"], "timeout")

    def test_premature_and_postterminal_trace_rejected(self):
        with self.assertRaises(ValueError):
            doorway_fixture(actions=[], poses=[], rewards=[])
        with self.assertRaises(ValueError):
            doorway_fixture(goal=[2, 2])


if __name__ == "__main__":
    unittest.main()
