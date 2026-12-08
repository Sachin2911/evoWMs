import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.fourrooms.grid import create, distribute, file_digest, rows_for, verify_test_task


class GridChecks(unittest.TestCase):
    def test_grid_uses_all_predeclared_seeds_and_milestones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"design.json").write_text('{"upper_budget":8}')
            with patch("experiments.fourrooms.grid.load_cases",return_value=[None]*100):
                rows = list(rows_for(root,"test",[3],block=100))
        self.assertEqual({r["seed"] for r in rows},set(range(10)))
        self.assertEqual({r["method"] for r in rows if r["seed"]==3},{"ccpo"})
        self.assertTrue(all(r["action_seeds"]==[0,1,2] for r in rows if r["method"]=="ccpo"))
        for mode in (True,False):
            evo = [r for r in rows if r["seed"]==0 and r["variant"]=="A1" and
                   r["method"]=="evolution" and r["exact"]==mode]
            self.assertEqual(len(evo),6)
        groups = distribute(rows,52)
        self.assertEqual(sorted(i for g in groups for i in g),list(range(len(rows))))
        with self.assertRaises(ValueError):
            distribute(rows,101)

    def test_lock_rejects_changed_inputs_task_and_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"design.json").write_text('{"upper_budget":2}')
            splits = root/"splits"
            splits.mkdir()
            (splits/"index.json").write_text("{}")
            (splits/"test-A1.jsonl").write_text("dummy")
            (splits/"test-A2.jsonl").write_text("dummy")
            weights = root/"test.pt"
            weights.write_bytes(b"original")
            review = root/"review.json"
            review.write_text('{"pilot":"reviewed"}')
            (root/"ccpo-sensitivity").mkdir()
            selected = root/"ccpo-sensitivity/long/seed-0/policy.pt"
            selected.parent.mkdir(parents=True)
            selected.write_bytes(b"selected")
            decision_path = root/"ccpo-sensitivity/selection.json"
            decision = dict(chosen="long",seed0_checkpoint=str(selected),
                            seed0_checkpoint_sha256=file_digest(selected))
            env = root/"environment"
            env.mkdir()
            (env/"image.sha256").write_text("pinned image identity")
            (env/"freeze.txt").write_text("framework==1")
            for seed in range(10):
                directory = root/"models"/f"seed-{seed}"/"qualification"
                directory.mkdir(parents=True)
                (directory/"qualification.json").write_text('{"qualified":true}')
            row = dict(manifest=str(splits),split="test",variant="A1",method="base",seed=0,
                       checkpoint=str(weights),policy=None,archive=None,output=str(root/"eval"),
                       lock=str(root/"grids/test/protocol.json"),first=0,count=1,
                       upper_budget=2,action_seeds=[0],exact=False)
            ccpo = {**row,"variant":"A2","method":"ccpo","checkpoint":None,
                    "policy":str(selected),"output":str(root/"ccpo-eval"),"action_seeds":[0,1,2]}
            with patch("experiments.fourrooms.grid.rows_for",return_value=[row,ccpo]):
                for change in ({"seed0_checkpoint":"wrong"},{"seed0_checkpoint_sha256":"wrong"}):
                    decision_path.write_text(json.dumps({**decision,**change}))
                    review.write_text(json.dumps({"selection_sha256":file_digest(decision_path)}))
                    with self.assertRaisesRegex(ValueError,"adjudicated checkpoint"):
                        create(root,"test",1,pilot_review=review)
                    self.assertFalse((root/"grids/test/protocol.json").exists())
                decision_path.write_text(json.dumps(decision))
                with self.assertRaisesRegex(ValueError,"development review differs"):
                    create(root,"test",1,pilot_review=review)
                review.write_text(json.dumps({"selection_sha256":file_digest(decision_path)}))
                lock = create(root,"test",1,pilot_review=review)
                (env/"freeze.txt").write_text("framework==2")
                with self.assertRaisesRegex(ValueError,"existing protocol differs"):
                    create(root,"test",1,pilot_review=review)
            self.assertEqual(lock["tasks"],2)
            self.assertEqual(lock["input_sha256"][str(env/"image.sha256")],file_digest(env/"image.sha256"))
            verify_test_task(SimpleNamespace(**row))
            with self.assertRaises(ValueError):
                verify_test_task(SimpleNamespace(**{**row,"upper_budget":4}))
            with patch("experiments.fourrooms.grid.head",return_value="bad"):
                with self.assertRaises(ValueError):
                    verify_test_task(SimpleNamespace(**row))
            weights.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_test_task(SimpleNamespace(**row))


if __name__ == "__main__":
    unittest.main()
