import json
import tarfile
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.fourrooms.final_release import check_grid_coverage, development_bundle, pinned_supplement_models, sensitivity_receipts, SEEDS
from experiments.fourrooms.grid import encode, task_signature
from experiments.fourrooms.prepare import directory, preparations
from experiments.fourrooms.publish import save, sha


class FinalReleaseTests(unittest.TestCase):
    def test_original_pilot_bundle_is_portable_deterministic_and_verifies_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grid = root/"grids/dev"
            grid.mkdir(parents=True)
            result = root/"evaluations/dev/learned/seed-0/A1/base/0000"
            result.mkdir(parents=True)
            task = dict(manifest=str(root/"splits"),split="tune",variant="A1",method="base",seed=0,
                        checkpoint=str(root/"dynamics.pt"),policy=None,archive=None,output=str(result),
                        lock=None,first=0,count=1,upper_budget=10,action_seeds=[0],exact=False)
            commit = "b"*40
            files = {}
            for fname in ("summaries.jsonl.gz","trajectories.jsonl.gz","counterfactuals.jsonl.gz"):
                (result/fname).write_bytes(fname.encode())
                files[fname] = sha(result/fname)
            cfg = {k:task[k] for k in ("variant","method","seed","split","first","count","action_seeds","exact","upper_budget")}
            save(result/"done.json",dict(configuration={**cfg,"commit":commit,"inputs":{"splits":"x","dynamics":"y"}},
                                        provenance=dict(commit=commit,job=1),rows=4,files=files))
            (grid/"tasks.jsonl").write_text(encode(task)+"\n")
            save(grid/"workers.json",[[0]])
            save(grid/"protocol.json",dict(phase="dev",study_root=str(root),seeds=[0],tasks=1,
                 grid_sha256=sha(grid/"tasks.jsonl"),assignments_sha256=sha(grid/"workers.json"),
                 workers=1,commit=commit,task_signatures=[task_signature(task)],
                 input_sha256={str(root/"splits/index.json"):"x",task["checkpoint"]:"y"}))
            save(root/"reports/dev/pilot-review.json",dict(scored_episodes=4,grid_sha256=sha(grid/"tasks.jsonl"),
                                                         protocol_sha256=sha(grid/"protocol.json")))
            dest = root/"release/pilot.tar.gz"
            def bundle(path):
                return development_bundle(root,path,expected_tasks=1,expected_episodes=4)
            self.assertEqual(bundle(dest)["tar_members"],7)
            with tarfile.open(dest) as archive:
                for member in archive.getmembers():
                    self.assertFalse(Path(member.name).is_absolute())
                    self.assertEqual(archive.extractfile(member).read(),(root/member.name).read_bytes())
                    self.assertEqual((member.mtime,member.uid,member.gid),(0,0,0))
            second = root/"release/other.tar.gz"
            bundle(second)
            self.assertEqual(sha(dest),sha(second))
            second.write_bytes(b"preserve")
            with self.assertRaisesRegex(ValueError,"existing development bundle differs"):
                bundle(second)
            self.assertEqual(second.read_bytes(),b"preserve")
            (result/"trajectories.jsonl.gz").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"shard checksum mismatch"):
                bundle(dest)

    def test_secondary_model_links_bind_both_initial_policy_bytes_and_hub_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            index=root/"model-index.json"
            files,hashes=[],{}
            for schedule in ("long","progressive"):
                rel=f"ccpo-sensitivity/{schedule}/seed-0/policy.pt"
                policy=root/rel
                policy.parent.mkdir(parents=True)
                policy.write_bytes(schedule.encode())
                hashes[schedule]=sha(policy)
                files.append(dict(path=rel,sha256=hashes[schedule],schedule=schedule,commit="b"*40,job=123))
            save(index,{"files":files})
            verified=root/"hub/ccpo-sensitivity/model-verified.json"
            save(verified,dict(repo="owner/model",prefix="releases/ccpo-sensitivity-abc",revision="a"*40,
                               index_sha256=sha(index),job=100,upload_commit="b"*40,
                               reloaded_models=[r["path"] for r in files]))
            dest=root/"final"
            with patch("experiments.fourrooms.final_release.hf_hub_download",return_value=index) as hub:
                pinned_supplement_models(root,hashes,dest,lambda *args: None,{"job":4,"commit":"d"*40})
                links=json.loads((dest/"frozen-models.json").read_text())
                self.assertTrue(all("a"*40 in row["url"] for row in links["models"].values()))
                self.assertEqual(set(links["models"]),set(hashes))
                self.assertEqual(hub.call_args.kwargs["revision"],"a"*40)
                policy.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"differs from pinned model"):
                    pinned_supplement_models(root,hashes,dest,lambda *args: None,{})

    def test_final_index_requires_verified_sensitivity_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root/"hub"/"ccpo-sensitivity"
            selection = root/"ccpo-sensitivity"/"selection.json"
            producer = {"commit":"c"*40,"job":42}
            save(selection,producer)
            selection.with_suffix(".md").write_text("Development selection")
            catalog = stage/"selection.json"
            save(catalog,{"models":["model.pt"]})
            for kind in ("dataset","model"):
                save(stage/f"{kind}-spec.json",{"files":[{"path":str(catalog.relative_to(root)),**producer}]})
                receipt = dict(repo="org/sensitivity",type=kind,revision="a"*40,index_sha256="0"*64,
                               prefix="releases/ccpo-sensitivity-123",url="fixture",
                               job="11",upload_commit="a"*40)
                save(stage/f"{kind}-receipt.json",receipt)
                save(stage/f"{kind}-verified.json",{**receipt,"verified_files":1,"verification_job":"13",
                                                    "code_revision":"b"*40,"reloaded_models":["model.pt"]})
            rows = []
            def add(kind,path,source):
                rows.append((path,source))
            locked = {str(selection):sha(selection)}
            sensitivity_receipts(root,add,locked)
            self.assertEqual(len(rows),7)
            self.assertIn((stage/"model-verified.json",{"commit":"b"*40,"job":"13"}),rows)
            report = stage/"dataset-verified.json"
            data = json.loads(report.read_text())
            save(report,{**data,"revision":"c"*40})
            with self.assertRaisesRegex(ValueError,"verification differs"):
                sensitivity_receipts(root,add,locked)

    def test_grid_coverage_exposes_missing_checkpoint_and_missing_ccpo_on_failed_seed(self):
        root = Path("/study")
        failed = {8}
        tasks = []
        for seed in SEEDS:
            methods = list(preparations()) + [(v,m,None) for v in ("A1","A2") for m in ("replan","base")]
            for v,m,k in methods:
                if seed in failed and m != "ccpo":
                    continue
                for exact in ((False,True) if k else (False,)):
                    folder = directory(root,seed,v,m,k,exact)
                    for milestone in ((16,64,256) if k else (None,)):
                        tasks.append(dict(seed=seed,method=m,variant=v,exact=exact,
                                          archive=str(folder/f"archive-{milestone}.json") if k else None,
                                          policy=str(folder/"policy.pt") if m in ("bc","ccpo") else None))
        check_grid_coverage(root,tasks,failed)
        with self.assertRaisesRegex(ValueError,"1 missing"):
            check_grid_coverage(root,[t for t in tasks if t["seed"]!=8],failed)
        with self.assertRaisesRegex(ValueError,"1 missing"):
            check_grid_coverage(root,tasks[1:],failed)
