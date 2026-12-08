import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.fourrooms.pilot_hub import build, sha
from experiments.fourrooms.world import Case, Geometry


class PilotHubTests(unittest.TestCase):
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
