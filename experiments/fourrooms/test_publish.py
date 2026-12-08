import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from experiments.fourrooms.dynamics import CLASSES, FEATURES, network
from experiments.fourrooms.publish import check_downloads, inventory, private_repo, safe_path
from experiments.fourrooms.world import Case, sample_geometry


class PublicationTests(unittest.TestCase):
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
            index = dict(files=[dict(path="metrics.csv"),dict(path="trajectories.jsonl.gz")])
            result = verify_result_release(index,folder)
            self.assertEqual((result["scored_traces"],result["primary_metrics"]), (3,5))
            self.assertEqual(set(result["replayed"]), {"A1","A2"})
