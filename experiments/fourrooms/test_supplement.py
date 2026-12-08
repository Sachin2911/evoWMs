import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.fourrooms import supplement as study
from experiments.fourrooms.grid import file_digest, verify_test_task, head
from experiments.fourrooms.publish import save


def development(root):
    splits = root/"splits"
    splits.mkdir()
    for filename in ("index.json","test-A2.jsonl"):
        (splits/filename).write_text("{}")
    study_dir = root/"ccpo-sensitivity"
    summaries = []
    for index,name in enumerate(("original",*study.CANDIDATES)):
        folder = study_dir/name/"seed-0"
        folder.mkdir(parents=True)
        policy = folder/"policy.pt"
        policy.write_bytes(name.encode())
        prep = folder/"preparation.json"
        save(prep,{})
        producer = dict(candidate=name,checkpoint_sha256=file_digest(policy),preparation_sha256=file_digest(prep),
                        job=str(200+index),commit=head())
        save(folder/"producer.json",producer)
        item = dict(candidate=name,checkpoint=str(policy),checkpoint_sha256=file_digest(policy),producer=producer,
                    seed=0,split="tune",preparation_sha256=file_digest(prep),schedule=study.SCHEDULES[name],
                    goal_rate=float(index>0),endpoint_excess=float(index))
        summaries.append(item)
        save(folder/"candidate.json",item)
    best=summaries[0]
    decision = study_dir/"selection.json"
    save(decision,dict(selection_rule=study.RULE,chosen="original",candidates=summaries,
                       seed0_checkpoint=best["checkpoint"],seed0_checkpoint_sha256=best["checkpoint_sha256"]))
    primary_dir = root/"grids/test"
    primary_dir.mkdir(parents=True)
    protocol = primary_dir/"protocol.json"
    grid = primary_dir/"tasks.jsonl"
    grid.write_text(json.dumps(dict(method="ccpo",seed=0,variant="A2",split="test",exact=False,upper_budget=10,
                                    policy=best["checkpoint"],action_seeds=study.REPEATS,first=0,count=100,
                                    checkpoint=None,archive=None,manifest=str(splits),lock=str(protocol),
                                    output=str(root/"evaluations/test/main")))+"\n")
    inputs = {str(p):file_digest(p) for p in (decision,splits/"index.json",splits/"test-A2.jsonl")}
    inputs[best["checkpoint"]]=best["checkpoint_sha256"]
    save(protocol,dict(phase="test",commit=head(),study_root=str(root),settings={"upper_budget":10},
                       input_sha256=inputs,grid_sha256=file_digest(grid)))
    return study_dir


def fixture_rows():
    return [dict(key=dict(geometry=str(g),action_seed=a,budget=b),reached=True,safe_arrival=(b>=1),
                 exposure=1,reward=.7) for b in study.BUDGETS for g in range(100) for a in study.REPEATS]


class SecondaryCCPOTests(unittest.TestCase):
    def test_seal_scoring_and_summary_are_separate_from_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            study_dir=development(root)
            cases=[SimpleNamespace(geometry=SimpleNamespace(id=str(i))) for i in range(100)]
            with patch.object(study,"load_cases",return_value=cases):
                lock=study.freeze(root)
                self.assertEqual(study.freeze(root),lock)
            self.assertEqual((lock["workers"],lock["episodes"]),(20,4200))
            with patch.object(study,"evaluate") as evaluate:
                study.run(root,0)
                verify_test_task(evaluate.call_args.args[0])
                study.run(root,19)
                self.assertEqual(evaluate.call_args.args[0].first,90)
            _,rows=study.load(root)
            self.assertEqual({Path(r["output"]).parent.name for r in rows},set(study.CANDIDATES))
            for r in rows:
                save(Path(r["output"])/"done.json",{"provenance":{"commit":head(),"job":"111"}})
            with patch.object(study,"verify_shards",side_effect=lambda tasks,sha:fixture_rows()) as verify:
                self.assertEqual(study.reduce(root),4200)
                self.assertEqual([len(c.args[0]) for c in verify.call_args_list],[10,10])
                self.assertNotEqual(verify.call_args_list[0].args[0][0]["policy"],verify.call_args_list[1].args[0][0]["policy"])
            receipt=study.read(root/"reports/ccpo-supplement/receipt.json")
            self.assertEqual(len(receipt["shards"]),20)
            for filename,sha in receipt["files"].items():
                self.assertEqual(file_digest(root/"reports/ccpo-supplement"/filename),sha)
            (study_dir/"long/seed-0/policy.pt").write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError,"locked input changed"):
                study.run(root,0)

    def test_reject_late_seal_and_unlinked_producer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=development(root)/"long/seed-0"
            cases=[SimpleNamespace(geometry=SimpleNamespace(id=str(i))) for i in range(100)]
            with patch.object(study,"load_cases",return_value=cases):
                score=root/"evaluations/test/primary/trajectories.jsonl.gz"
                score.parent.mkdir(parents=True)
                score.touch()
                with self.assertRaisesRegex(ValueError,"after held-out scores"):
                    study.freeze(root)
                score.unlink()
                original=study.read(folder/"producer.json")
                save(folder/"producer.json",{**original,"job":"unmatched"})
                with self.assertRaisesRegex(ValueError,"differs from adjudication"):
                    study.freeze(root)
            self.assertFalse(study.grid_files(root)[0].exists())

    def test_event_rates_and_balanced_repeats(self):
        rows=fixture_rows()
        result=study.budget_summary("long",rows)
        self.assertEqual(result[0]["overrun_rate"],1.)
        self.assertEqual(result[0]["mean_positive_overrun"],1.)
        self.assertEqual(result[1]["safe_goal_rate"],1.)
        self.assertIsNone(result[1]["mean_positive_overrun"])
        with self.assertRaisesRegex(ValueError,"unbalanced"):
            study.budget_summary("long",rows[:-1]+[rows[-2]])


if __name__=="__main__":
    unittest.main()
