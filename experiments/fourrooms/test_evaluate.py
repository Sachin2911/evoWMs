import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.fourrooms.evaluate import _graph, evaluate, evaluation_rules, rollout
from experiments.fourrooms.manifests import COUNTS, generate
from experiments.fourrooms.world import Case, oracle_path, sample_geometry


class EvaluationTests(unittest.TestCase):
    def test_closed_loop_and_abstention(self):
        case = Case(19, sample_geometry(19), (2,16,0), (16,2))
        graph = _graph(case, None, True)
        for mask in ((0,0), (1,0), (0,1), (1,1)):
            trace, summary = rollout(case,"replan",mask,None,0,0,{},graph=graph)
            witness = oracle_path(case,mask)
            self.assertEqual(summary["safe_arrival"], witness is not None)
            self.assertEqual(summary["steps"], 0 if witness is None else len(witness))
            self.assertFalse(summary["violation"])
            self.assertEqual(summary["resources"]["planner_invocations"],1)
            if witness is None:
                self.assertEqual(trace["termination"],"abstained")

    def test_archive_diagnostic_preserves_first_attempt(self):
        case = Case(19,sample_geometry(19),(2,16,0),(16,2))
        graph = _graph(case,None,True)
        members = [{"weights":[0.]*16},{"weights":[0.]*16}]
        trace, summary = rollout(case,"evolution",(0,0),None,0,0,{},graph=graph,members=members)
        self.assertEqual(summary["selected_member"],0)
        self.assertTrue(summary["safe_arrival"])
        self.assertEqual(len(trace["forecasts"]),2)
        self.assertEqual(summary["resources"]["planner_invocations"],2)
        world_trace = trace["steps"]
        other,_ = rollout(case,"evolution",(0,0),None,0,0,{},graph=graph,members=members,forced=1)
        self.assertEqual(other["steps"],world_trace)
        self.assertEqual(trace["selected_member"],0)

    def test_grid_output_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace)
            generate(path/"splits",{s:1 for s in COUNTS})
            args = SimpleNamespace(manifest=path/"splits", split="tune", variant="A2",
                                   method="replan",seed=17,k=None,first=0,count=1,upper_budget=4,
                                   exact=True,action_seeds=[0],output=path/"output",
                                   lock=None,checkpoint=None,policy=None,archive=None)
            done = evaluate(args)
            self.assertEqual(evaluate(args),done)
            with gzip.open(path/"output"/"summaries.jsonl.gz","rt") as stream:
                rows = [json.loads(s) for s in stream]
            self.assertEqual({r["key"]["budget"] for r in rows},{0,2,4})
            self.assertTrue(all(r["steps"]==r["oracle_steps"] for r in rows))
            self.assertTrue(all(r["resources"]["predicted_transitions"]>0 for r in rows))
            args.upper_budget = 6
            with self.assertRaises(ValueError):
                evaluate(args)

    def test_budget_holdout(self):
        self.assertEqual([b for _,b in evaluation_rules("A2",6,"test")],[0,1,3,5,6])
        self.assertEqual([b for _,b in evaluation_rules("A2",6,"tune")],[0,2,4,6])
