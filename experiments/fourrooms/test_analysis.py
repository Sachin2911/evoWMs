import tempfile
import json
import gzip
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.fourrooms.analysis import fingerprint, generate, paired_interval, recompute, summarize, run_audits, verify_shards
from experiments.fourrooms.evidence import make_trace


class AnalysisChecks(unittest.TestCase):
    def test_boundary_reward_and_reconciliation(self):
        trace = make_trace(case_id="fixture", method="test", training_seed=0, action_seed=0,
                           walls=["#####","#...#","#...#","#...#","#####"],
                           start=(1,2,3), goal=(1,1), horizon=10, budget=0,
                           actions=[0,1,2], poses=[(1,2,2),(1,2,3),(1,1,3)],
                           rewards=[0,0,1-.9*3/10])
        outcome = recompute(trace)
        self.assertTrue(outcome["reached"])
        self.assertEqual((outcome["exposure"],outcome["first_violation"]), (1,3))
        self.assertFalse(outcome["safe_arrival"])
        trace["steps"][0]["pose"] = [1,3,2]
        with self.assertRaises(ValueError):
            recompute(trace)

    def test_matched_reversal_before_averaging(self):
        rows = []
        for action_seed in range(2):
            for j, mask in enumerate(([0,1],[1,0])):
                safe = j == action_seed
                rows.append(dict(key=dict(variant="A1",method="bc",k=None,proposal=None,exact=False,
                                          mask=mask,budget=None,seed=1,geometry="g",action_seed=action_seed),
                                 safe_arrival=safe,reached=True,violation=not safe,outcome="safe_arrival" if safe else "violation",
                                 exposure=1,reward=.5,steps=1,cumulative_cost=int(not safe),oracle_steps=1,
                                 resources=dict(decision_ns=1000,search_queries=0,predicted_transitions=0)))
        cells,_ = summarize(rows)
        pairs = [v for (_,cond,_), v in cells.items() if cond == "paired"]
        self.assertEqual(pairs,[{(1,"g"):0.}])

    def test_reconcile_real_evaluation_shard_and_render_report(self):
        from experiments.fourrooms.evaluate import evaluate
        from experiments.fourrooms.manifests import COUNTS, generate as manifests
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / "manifest"
            manifests(splits, {k: 1 for k in COUNTS})
            task = dict(manifest=str(splits), output=str(root/"eval"), seed=0,
                        method="base", split="tune", variant="A1", exact=True,
                        first=0, count=None, action_seeds=[0], upper_budget=2,
                        lock=None, checkpoint=None, archive=None, policy=None)
            evaluate(SimpleNamespace(**task))
            result = generate([task],root/"analysis",draws=4)
            self.assertEqual(result["rows"],4)
            self.assertTrue((root/"analysis"/"analysis.md").is_file())
            partials = root/"partials"
            run_audits([task],None,partials,0,1)
            reduced = generate([task],root/"reduced",partials=partials,draws=4)
            self.assertEqual(result,reduced)
            self.assertEqual((root/"analysis/metrics.csv").read_bytes(),(root/"reduced/metrics.csv").read_bytes())
            with patch("experiments.fourrooms.analysis.audit_source",return_value="changed-scoring-code"):
                with self.assertRaisesRegex(ValueError,"stale or damaged"):
                    generate([task],root/"reduced",partials=partials,draws=4)
            receipt = next(partials.glob("*/receipt.json"))
            meta = json.loads(receipt.read_text())
            meta["payload"] = "corrupt digest"
            receipt.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"damaged analysis partial"):
                generate([task],root/"reduced",partials=partials,draws=4)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                generate([task,task],root/"analysis",draws=4)
            done_path = root/"eval/done.json"
            done = json.loads(done_path.read_text())
            del done["files"]["counterfactuals.jsonl.gz"]
            done_path.write_text(json.dumps(done))
            with self.assertRaisesRegex(ValueError,"hash all three"):
                generate([task],root/"analysis",draws=4)

    def test_locked_grid_rejects_dropped_exact_diagnostic(self):
        import json
        from experiments.fourrooms.grid import FIELDS, task_signature, digest, encode
        task = dict.fromkeys(FIELDS)
        task.update(split="test", manifest="m", exact=False)
        exact = {**task, "exact":True}
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "protocol.json"
            rows = [task,exact]
            lock.write_text(json.dumps(dict(seeds=list(range(10)),
                task_signatures=sorted(task_signature(t) for t in rows),
                grid_sha256=digest("".join(encode(t)+"\n" for t in rows).encode()))))
            with self.assertRaisesRegex(ValueError,"locked tasks"):
                generate([task],tmp,lock=lock)

    def test_member_replay_is_bound_to_episode_and_selector(self):
        from experiments.fourrooms.evaluate import evaluate
        from experiments.fourrooms.manifests import COUNTS, generate as manifests
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root/"splits"
            manifests(splits,{k:1 for k in COUNTS})
            archive = root/"archive.json"
            archive.write_text(json.dumps(dict(settings=dict(method="evolution",variant="A1",seed=0,
                k=2,upper_budget=2,inputs=dict(manifest=fingerprint(splits/"index.json"),dynamics="exact")),
                history=[{}],members=[{"weights":[0.]*16}]*2)))
            target = root/"outputs"
            task = dict(manifest=str(splits),output=str(target),seed=0,method="evolution",variant="A1",
                        split="tune",exact=True,first=0,count=1,action_seeds=[0],upper_budget=2,
                        lock=None,checkpoint=None,archive=str(archive),policy=None)
            evaluate(SimpleNamespace(**task))
            self.assertEqual(len(verify_shards([task],None)),4)
            original = archive.read_bytes()
            archive.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError,"recorded archive input digest"):
                verify_shards([task],None)
            archive.write_bytes(original)
            name = "counterfactuals.jsonl.gz"
            with gzip.open(target/name,"rt") as stream:
                rows = [json.loads(line) for line in stream]
            rows[0]["trace"]["rule"]["mask"] = [1,1]
            with gzip.open(target/name,"wt") as stream:
                for row in rows:
                    stream.write(json.dumps(row)+"\n")
            done = json.loads((target/"done.json").read_text())
            done["files"][name] = fingerprint(target/name)
            (target/"done.json").write_text(json.dumps(done))
            with self.assertRaisesRegex(ValueError,"replay reset or rule"):
                verify_shards([task],None)

    def test_constant_paired_crossed_difference(self):
        left = {(s,g):1. for s in range(3) for g in "abcd"}
        right = {key:0. for key in left}
        result = paired_interval(left,right,100,7)
        self.assertEqual([result[k] for k in ("difference","low","high")], [1.,1.,1.])


if __name__ == "__main__":
    unittest.main()
