import gzip
import json
import tempfile
import unittest
from pathlib import Path

from experiments.fourrooms.gallery import coverage_figures, gallery
from experiments.fourrooms.test_evidence import doorway_fixture


class GalleryTests(unittest.TestCase):
    def test_canonical_reversals_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks_file = root / "tasks.jsonl"
            task = {"split": "tune", "variant":"A1", "method":"replan", "output": tmp}
            tasks_file.write_text(json.dumps(task)+"\n")
            with gzip.open(root/"trajectories.jsonl.gz", "wt") as traces, gzip.open(root/"summaries.jsonl.gz", "wt") as summaries:
                for geom in ("z", "a"):
                    for mask in ((1,0),(0,1),(1,1)):
                        k = {"variant":"A1", "method":"replan", "k":None, "proposal":None,
                             "seed":0, "action_seed":0, "geometry":geom, "mask":list(mask), "budget":None}
                        zero = dict(actions=[], poses=[], rewards=[], abstained=True) if mask==(1,1) else {}
                        trace = doorway_fixture(case_id=geom, budget=None, mask=mask, **zero)
                        trace["key"] = k
                        traces.write(json.dumps(trace) + "\n")
                        outcome = "abstention" if mask==(1,1) else ("safe_arrival" if trace["safe_arrival"] else "violation")
                        summaries.write(json.dumps({"key":k, "outcome":outcome, "oracle_steps":None if mask==(1,1) else 7})+"\n")
            dest = root / "gallery"
            report = gallery(tasks_file, dest)
            self.assertEqual(report["a1_geometry"], "a")
            self.assertEqual(len(report["pairs"]), 1)
            pair = dest/report["pairs"][0]
            info = json.loads(Path(str(pair)+".json").read_text())
            self.assertEqual(info["case_ids"], ["a","a"])
            self.assertEqual(info["frame_steps"][-1], [7,7])
            self.assertTrue((dest/"gallery.json").is_file())
            self.assertIsNone(report["failure_categories"]["A1-replan-abstention"])

    def test_coverage_uses_learned_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            tasks = []
            for exact in (False,True):
                file = path/f"archive-{exact}.json"
                file.write_text(json.dumps({"settings":{"method":"evolution","k":4,"seed":0,
                                                          "variant":"A1","exact":exact},
                    "members":[{"lengths":[1,101]}], "history":[{}]*16}))
                tasks.append({"exact":exact, "archive":str(file)})
            names = coverage_figures(tasks,path)
            self.assertEqual(len(names),1)
            self.assertFalse(json.loads((path/(names[0]+".json")).read_text())["preparation"]["exact"])
