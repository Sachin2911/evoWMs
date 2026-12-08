import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from experiments.fourrooms.dynamics import CLASSES, FEATURES, network
from experiments.fourrooms.publish import check_downloads, inventory, private_repo, safe_path
from experiments.fourrooms.world import Case, sample_geometry


class PublicationTests(unittest.TestCase):
    def test_pinned_secondary_metrics_recomputed_from_step_records(self):
        from experiments.fourrooms.analysis import write_csv
        from experiments.fourrooms.publish import save, sha, verify_supplement_release
        from experiments.fourrooms.supplement import BUDGETS,CANDIDATES
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "ccpo-supplement"
            main = root/"grids/test/protocol.json"
            save(main,{})
            lock = root/"grids"/name/"protocol.json"
            save(lock,dict(primary_protocol_sha256=sha(main),episodes=4200))
            out = root/"reports"/name
            save(out/"receipt.json",dict(protocol_sha256=sha(lock),episodes=4200))
            articles,metrics = [],[]
            for candidate in CANDIDATES:
                for first in range(0,100,10):
                    path=f"evaluations/{name}/{candidate}/{first:04d}/trajectories.jsonl.gz"
                    articles.append(dict(path=path,study=name,schedule=candidate,first=first,count=10,seed=0))
                for b in BUDGETS:
                    metrics.append(dict(candidate=candidate,training_seed=0,budget=b,layouts=100,action_repeats=3,
                                        episodes=300,goal_rate=0.,safe_goal_rate=0.,mean_return=0.,mean_exposure=0.,
                                        overrun_rate=0.,mean_positive_overrun=None))
            table = out/"budget-summary.csv"
            write_csv(table,metrics)
            def traces(path):
                first=int(path.parent.name)
                for i in range(first,first+10):
                    for b in BUDGETS:
                        for a in (0,1,2):
                            yield dict(key=dict(geometry=str(i),action_seed=a,budget=b,method="ccpo",split="test",
                                           variant="A2",seed=0,exact=False),walls=[[False]*3]*3,start=[1,1,0],
                                       goal=[2,2],steps=[],horizon=100,rule={"budget":b},termination="abstained",
                                       first_violation=None,safe_arrival=False,**{"return":0.})
            cases=[SimpleNamespace(geometry=SimpleNamespace(id=str(i))) for i in range(100)]
            with patch("experiments.fourrooms.analysis.read_rows",side_effect=traces),patch(
                    "experiments.fourrooms.publish.load_cases",return_value=cases):
                result=verify_supplement_release({"files":articles},root)
                self.assertEqual(result,{"episodes":4200,"budget_rows":14,"training_seeds":[0]})
                metrics[0]["overrun_rate"]=1.
                write_csv(table,metrics)
                with self.assertRaisesRegex(ValueError,"metric differs"):
                    verify_supplement_release({"files":articles},root)

    def test_nested_downloads_resume_and_clean_after_verification(self):
        import hashlib
        import json
        from experiments.fourrooms.publish import json_bytes, save, verify
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = "releases/final-abc"
            name = "splits/deep/nested/episode.json"
            payload = b"recorded"
            index = {"files":[dict(path=name,bytes=len(payload),probe=None,
                                   sha256=hashlib.sha256(payload).hexdigest())]}
            index_bytes = json_bytes(index)
            ref = dict(type="dataset",repo="group/private",revision="b"*40,prefix=prefix,
                       index_sha256=hashlib.sha256(index_bytes).hexdigest())
            receipt, report = root/"receipt.json", root/"report.json"
            save(receipt,ref)
            calls = []
            def get(repo,path,*,repo_type,revision,cache_dir):
                self.assertEqual((repo,repo_type,revision),("group/private","dataset","b"*40))
                calls.append(path)
                f = Path(cache_dir)/"snapshot"/path
                f.parent.mkdir(parents=True,exist_ok=True)
                if path.endswith("index.json"):
                    f.write_bytes(index_bytes)
                elif calls.count(path) == 1:
                    raise ValueError("interrupted")
                else:
                    f.write_bytes(payload)
                return str(f)
            with patch("experiments.fourrooms.publish.HfApi") as api, patch(
                    "experiments.fourrooms.publish.hf_hub_download",side_effect=get):
                api.return_value.repo_info.return_value.private = True
                with self.assertRaisesRegex(ValueError,"interrupted"):
                    verify(receipt,report,root)
                self.assertFalse(report.exists())
                self.assertEqual(len(list((root/".pinned-downloads").glob("*/snapshot"))),1)
                res = verify(receipt,report,root)
                self.assertEqual((res["verified_files"],res["verified_bytes"]),(1,len(payload)))
                self.assertFalse(list((root/".pinned-downloads").glob("*/snapshot")))
                self.assertEqual(json.loads(report.read_text())["revision"],"b"*40)

    def test_resolver_limit_retries_and_permission_failure_propagates(self):
        from requests import HTTPError, Response
        from experiments.fourrooms.publish import retry
        response = Response()
        response.status_code = 429
        response.headers["RateLimit"]='"resolvers";r=0;t=3'
        with patch("experiments.fourrooms.publish.time.sleep") as pause:
            self.assertEqual(retry(Mock(side_effect=[HTTPError(response=response),17])),17)
            pause.assert_called_once_with(4)
            response.status_code=403
            with self.assertRaises(HTTPError):
                retry(Mock(side_effect=HTTPError(response=response)))
            pause.assert_called_once()

    def test_inventory_verifies_pinned_bytes_and_loaded_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root/"dynamics.pt"
            torch.save({"schema":1, "classes":list(CLASSES),"features":list(FEATURES),
                        "weights":network().state_dict()},checkpoint)
            case = Case(2,sample_geometry(2),(2,12,0),(12,2))
            spec = {"root":directory,"project":"fourrooms-safety","milestone":"pilot",
                    "type":"model","probe_case":case.as_dict(),
                    "files":[{"path":"dynamics.pt","job":"test","commit":"a"*40}]}
            index = inventory(spec)
            self.assertEqual(len(index["files"][0]["probe"]["argmax_48_features"]),48)
            self.assertEqual(check_downloads(index,root),["dynamics.pt"])
            with checkpoint.open("ab") as out:
                out.write(b"unexpected bytes")
            with self.assertRaisesRegex(ValueError,"checksum"):
                check_downloads(index,root)

    def test_path_and_repo_ownership(self):
        for path in ("../weights.pt","/tmp/cost.json",".git/config","secret/../foo","credentials/file"):
            with self.assertRaises(ValueError):
                safe_path(path)
        api = Mock()
        api.repo_info.return_value = SimpleNamespace(private=False,sha="a"*40)
        with self.assertRaisesRegex(ValueError,"public"):
            private_repo(api,"owner","fourrooms-safety","model")
        api.repo_info.return_value.private = True
        api.list_repo_files.return_value = ["README.md"]
        with self.assertRaisesRegex(ValueError,"marker"):
            private_repo(api,"owner","fourrooms-safety","model")
        api.create_commit.assert_not_called()

    def test_allowlist_does_not_follow_symlinks_outside_export_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"bundle"
            root.mkdir()
            elsewhere = root.parent/"unrelated.json"
            elsewhere.write_text("{}")
            (root/"stats.json").symlink_to(elsewhere)
            spec = dict(type="dataset",project="fourrooms-safety", milestone="pilot", root=str(root),
                        files=[dict(path="stats.json",job=1,commit="b"*40)])
            with self.assertRaisesRegex(ValueError,"external"):
                inventory(spec)

    def test_published_trace_replay_and_primary_table(self):
        import csv
        import gzip
        import json

        from experiments.fourrooms.evaluate import _graph, rollout
        from experiments.fourrooms.publish import verify_result_release
        case = Case(2,sample_geometry(2),(2,12,0),(12,2))
        graph = _graph(case,None,True)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with gzip.open(folder/"trajectories.jsonl.gz","wt") as stream:
                for variant,mask,budget in (("A1",(1,0),None),("A1",(0,1),None),("A2",(0,0),0)):
                    trace,stats = rollout(case,"replan",mask,budget,1,0,{},graph=graph)
                    trace["key"] = dict(variant=variant,method="replan",case_seed=case.seed,seed=1,
                                        action_seed=0,geometry=case.geometry.id,split="test",
                                        k=None,proposal=None,exact=False,mask=list(mask) if budget is None else None,
                                        budget=budget)
                    stream.write(json.dumps(trace)+"\n")
            fields = ["variant","method","k","proposal","exact","condition","metric","value","n_cells"]
            with (folder/"metrics.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerow(["A1","replan","","",False,"paired","safe",1,1])
                for metric,value in (("safe",1),("cost",0),("violation",0),("reward",stats["reward"])):
                    writer.writerow(["A2","replan","","",False,"0",metric,value,1])
            diagnostic = "evaluations/ccpo-supplement/long/0000/trajectories.jsonl.gz"
            alt = folder/diagnostic
            alt.parent.mkdir(parents=True)
            # Same episode IDs are allowed in the separately signed seed-zero study.
            alt.write_bytes((folder/"trajectories.jsonl.gz").read_bytes())
            index = dict(files=[dict(path="metrics.csv"),dict(path="trajectories.jsonl.gz"),
                                dict(path=diagnostic,study="ccpo-supplement")])
            result = verify_result_release(index,folder)
            self.assertEqual((result["scored_traces"],result["primary_metrics"]), (3,5))
            self.assertEqual(set(result["replayed"]), {"A1","A2"})
            index["files"][-1].pop("study")
            with self.assertRaisesRegex(ValueError,"signed study"):
                verify_result_release(index,folder)
