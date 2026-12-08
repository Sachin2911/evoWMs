import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.fourrooms.timing import PROTOCOL, configuration, reduce, timing_rules
from experiments.fourrooms.grid import file_digest


class TimingChecks(unittest.TestCase):
    def test_matched_partitioning(self):
        lock = {"timing":PROTOCOL,"seeds":[0,1]}
        self.assertEqual(configuration(lock,5), (1,1,4))
        with self.assertRaises(ValueError):
            configuration(lock,8)
        self.assertEqual(timing_rules("A2",8), [((0,0),0),((0,0),3),((0,0),8)])

    def test_reduce_requires_all_timed_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            lockpath=root/"grids/test/protocol.json"
            lockpath.parent.mkdir(parents=True)
            (root/"timing").mkdir()
            lockpath.write_text(json.dumps(dict(seeds=[0],timing=PROTOCOL,qualification_failed=[0],commit="pinned",
                                                settings={"upper_budget":4})))
            geometries=[SimpleNamespace(geometry=SimpleNamespace(id=str(i))) for i in range(16)]
            sort_ids=sorted(g.geometry.id for g in geometries)
            for worker in range(4):
                rows=[dict(variant="A2",method="ccpo",k=None,condition=str(b),seed=0,geometry=g,
                           action_seed=a,decision_ns=5000,predicted_transitions=0,search_queries=0,
                           preparation_seconds=None) for b in (0,1,4) for g in sort_ids[worker::4]
                      for a in (0,1,2)]
                (root/"timing"/f"worker-{worker:02d}.json").write_text(json.dumps(dict(
                    worker=worker,protocol_sha256=file_digest(lockpath),episodes=rows,
                    hardware={"cpu":"cpu","partition":"batch","threads":1,"commit":"pinned",
                              "node":f"node-{worker}","job":"101"})))
            with patch("experiments.fourrooms.timing.load_cases",return_value=geometries):
                self.assertEqual(reduce(root),144)
                path=root/"timing"/"worker-02.json"
                chunk=json.loads(path.read_text())
                chunk["hardware"]["commit"] = "stale"
                path.write_text(json.dumps(chunk))
                with self.assertRaisesRegex(ValueError,"producer revision"):
                    reduce(root)
                chunk["hardware"]["commit"] = "pinned"
                chunk["episodes"].pop()
                path.write_text(json.dumps(chunk))
                with self.assertRaisesRegex(ValueError,"missing expected"):
                    reduce(root)

if __name__=="__main__":
    unittest.main()
