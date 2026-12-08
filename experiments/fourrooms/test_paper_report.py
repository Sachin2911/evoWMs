import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.fourrooms.grid import file_digest
from experiments.fourrooms.paper_report import direction, interval, report


class PaperReportTests(unittest.TestCase):
    def test_null_and_adverse_intervals(self):
        row = {"difference":"0","low":"0","high":"0"}
        self.assertEqual(direction(row),"had a 95% interval of [0, 0]")
        row.update(difference="-.02",low="-.04",high="-.01")
        self.assertEqual(direction(row),"favoured matched random search")
        self.assertEqual(interval(row,True),"-2.0 [-4.0, -1.0]")

    def test_weak_policy_no_both_safe_pairs_and_receipt_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"analysis"
            timing = root/"timing"
            def js(rel,obj):
                dest=root/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(json.dumps(obj))
                return dest
            def csvfile(path,records):
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("w",newline="") as f:
                    if records:
                        writer=csv.DictWriter(f,fieldnames=list(records[0]))
                        writer.writeheader()
                        writer.writerows(records)
            qual = js("models/seed-0/qualification/qualification.json",
                      dict(seed=0,qualified=True,navigated=100,event_matches_both_routes=100,total=100,checkpoint_sha256="q"))
            js("models/seed-0/fit.json",dict(seed=0,checkpoint_sha256="q",train_transitions=20))
            candidates=[dict(candidate=n,checkpoint_sha256=n,upper_budget=2,curves=[
                dict(condition=0,mean_cost=.5),dict(condition=2,goals=96,n=96)]) for n in ("long","progressive")]
            sel=js("ccpo-sensitivity/selection.json",dict(chosen="original",competence_supported=False,
                   budget_adaptation_supported=False,candidates=candidates))
            taskfile=js("grids/test/tasks.jsonl",dict(policy=None))
            lock=js("grids/test/protocol.json",dict(phase="test",grid_sha256=file_digest(taskfile),seeds=[0],
                qualification_failed=[],input_sha256={str(p):file_digest(p) for p in (qual,sel)}))
            extra=js("grids/ccpo-supplement/protocol.json",{"schema":"secondary"})
            extra_csv=root/"reports/ccpo-supplement/budget-summary.csv"
            csvfile(extra_csv,[dict(candidate=n,training_seed=0,budget=b,episodes=300,goal_rate=1,safe_goal_rate=.5,
                    mean_return=.45,mean_exposure=2,overrun_rate=.5,mean_positive_overrun=1)
                    for n in ("long","progressive") for b in (0,1,2)])
            js("reports/ccpo-supplement/receipt.json",dict(files={extra_csv.name:file_digest(extra_csv)},
               protocol_sha256=file_digest(extra),primary_protocol_sha256=file_digest(lock),
               candidate_checkpoints={n:n for n in ("long","progressive")}))
            raw = []
            for b in (0,1,2):
                for metric,value in dict(safe=0,reached=0,reward=0,cost=.5,violation=.5).items():
                    raw.append(dict(variant="A2",method="ccpo",condition=b,metric=metric,value=value,
                                    exact="False",k="",proposal=""))
            csvfile(folder/"metrics.csv",raw)
            for name in ("paired-differences.csv","archive-resources.csv"):
                csvfile(folder/name,[])
            csvfile(folder/"route-switches.csv",[dict(method="ccpo",exact="False",k="",proposal="",
                    eligible_pairs="3",safe_route_switch_rate="0",both_safe_pairs="0",
                    loose_minus_tight_steps_given_both_safe="")])
            for name in ("latency.csv","amortization.csv"):
                csvfile(timing/name,[])
            with patch.dict(os.environ,SLURM_JOB_ID="900"):
                result = report(root,folder)
            text = result.read_text()
            self.assertIn("met the mean exposure budget at 2 of 3 thresholds",text)
            self.assertIn("| CCPO | 3 | 0.000 | 0 | — |",text)
            self.assertIn("Secondary A2 diagnostic with one training seed",text)
            self.assertEqual(json.loads((folder/"report-inputs.json").read_text())["output_sha256"],file_digest(result))
            sel.write_text(sel.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"changed after locking"):
                report(root,folder)


if __name__=="__main__":
    unittest.main()
