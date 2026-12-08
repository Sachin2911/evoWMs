import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.fourrooms.pilot_hub import build, sha, sensitivity_files
from experiments.fourrooms.world import Case, Geometry


class PilotHubTests(unittest.TestCase):
    def test_sensitivity_release_retains_unchosen_checkpoint_and_trace_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            study = root/"ccpo-sensitivity"
            prod = dict(job="99",commit="b"*40)
            candidates = []
            for name in ("original","long","progressive"):
                folder = root/"preparations/learned/seed-0/A2/ccpo" if name=="original" else study/name/"seed-0"
                dest = folder/"tune/0000"
                dest.mkdir(parents=True)
                for fname in ("policy.pt","preparation.json","producer.json"):
                    (folder/fname).write_bytes(name.encode())
                (folder/"producer.json").write_text(json.dumps(prod))
                checkpoint = sha(folder/"policy.pt")
                done = {"provenance":prod,"configuration":{"inputs":{"policy":checkpoint}},"files":{}}
                for fname in ("trajectories.jsonl.gz","counterfactuals.jsonl.gz","summaries.jsonl.gz"):
                    (dest/fname).write_bytes(b"data")
                    done["files"][fname] = sha(dest/fname)
                (dest/"done.json").write_text(json.dumps(done))
                row = dict(candidate=name,producer=prod,training_inputs={},checkpoint=str(folder/"policy.pt"),
                           checkpoint_sha256=checkpoint,preparation_sha256=sha(folder/"preparation.json"),
                           audit_producer=prod,shards=[dict(output=str(dest),receipt_sha256=sha(dest/"done.json"))])
                candidates.append(row)
                if name!="original":
                    (folder/"candidate.json").write_text(json.dumps(row))
            chosen = candidates[0]
            selection = {"candidates":candidates,"chosen":chosen["candidate"],
                         "seed0_checkpoint":chosen["checkpoint"],"seed0_checkpoint_sha256":chosen["checkpoint_sha256"],**prod}
            (study/"selection.json").write_text(json.dumps(selection))
            (study/"selection.md").write_text("Selected original.")
            tasks = [{"output":candidates[0]["shards"][0]["output"],"first":0}]
            files = []
            def record(kind,path,producer,**info):
                files.append((kind,path))
            with patch("experiments.fourrooms.ccpo_pilot.original_tasks",return_value=tasks):
                sensitivity_files(root,record)
                self.assertEqual(sum(k=="model" for k,p in files),3)
                self.assertEqual(sum(p.name=="trajectories.jsonl.gz" for k,p in files),3)
                first = Path(chosen["checkpoint"]).parent
                (first/"producer.json").write_text(json.dumps({**prod,"job":"wrong"}))
                with self.assertRaisesRegex(ValueError,"producer differs"):
                    sensitivity_files(root,record)
                (first/"producer.json").write_text(json.dumps(prod))
                shards = chosen["shards"]
                chosen["shards"] = []
                (study/"selection.json").write_text(json.dumps(selection))
                with self.assertRaisesRegex(ValueError,"coverage differs"):
                    sensitivity_files(root,record)
                chosen["shards"] = shards
                (study/"selection.json").write_text(json.dumps(selection))
                (dest/"trajectories.jsonl.gz").write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError,"differs from receipt"):
                    sensitivity_files(root,record)

    def test_qualification_allowlist_uses_producer_and_verifies_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root/"models/seed-0"
            qual = base/"qualification"
            qual.mkdir(parents=True)
            (base/"dynamics.pt").write_bytes(b"fixture")
            checkpoint = sha(base/"dynamics.pt")
            (qual/"qualification.json").write_text(json.dumps({
                "seed":0,"checkpoint_sha256":checkpoint,"qualified":True,"geometry_manifest":"fixture"}))
            (base/"fit.json").write_text(json.dumps({"checkpoint_sha256":checkpoint,"training":"fixture"}))
            with gzip.open(qual/"qualification-traces.jsonl.gz","wt") as f:
                f.write(json.dumps({"base":{"provenance":{"code_revision":"a"*40,"job_id":"10"}}})+"\n")
            (base/"secret.json").write_text("{}")
            case = Case(0, Geometry(("###","#.#","###")), (1,1,0), (1,1))
            with patch("experiments.fourrooms.pilot_hub.load_cases",return_value=[case]):
                counts = build(root,"qualification",[0])
            self.assertEqual(counts,{"model":3,"dataset":2})
            spec = json.loads((root/"hub/qualification/model-spec.json").read_text())
            self.assertEqual({r["job"] for r in spec["files"]},{"10"})
            self.assertTrue(all(r["commit"]=="a"*40 for r in spec["files"]))
            self.assertFalse(any("secret" in r["path"] for r in spec["files"]))
            (base/"dynamics.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"disagree"):
                build(root,"qualification",[0])
