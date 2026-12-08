import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.pointmaze import dynamics
from experiments.pointmaze.cases import generate


class DynamicsTests(unittest.TestCase):
    def test_simulator_collection_and_fitted_bootstrap_reload(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(dynamics,"SHARDS",1), patch.object(dynamics,"EPISODES",8):
            root=Path(temp)
            manifest=root/"manifest"
            generate(manifest,dict(train=6,pilot=1,qual=1,test=1),21,100)
            receipt=dynamics.collect(root,manifest,3,0)
            self.assertEqual(receipt,dynamics.collect(root,manifest,3,0))
            fit={r["case"] for r in receipt["trajectories"] if not r["validation"]}
            val={r["case"] for r in receipt["trajectories"] if r["validation"]}
            self.assertTrue(fit.isdisjoint(val))
            self.assertGreater(receipt["transitions"],100)
            for m in range(dynamics.MEMBERS):
                report=dynamics.fit(root,3,m,epochs=2)
                self.assertGreaterEqual(report["validation_windows"],16)
                self.assertGreater(report["unique_fit_transitions"],0)
                self.assertTrue(np.isfinite(report["validation_position_h16"]))
            result=dynamics.assemble(root,3)
            path=root/"models/seed-3/ensemble.npz"
            self.assertEqual(result["sha256"],dynamics.sha(path))
            model=dynamics.load_model(path)
            bank,_=dynamics.data_bank(root,3)
            s=np.tile(bank["state"][:11],(5,1,1))
            a=np.tile(bank["action"][:11],(5,1,1))
            y=model.step(s,a)
            for m in range(5):
                with np.load(path.parent/f"member-{m}.npz") as f:
                    single=dynamics.Ensemble(f)
                np.testing.assert_allclose(y[m],single.step(s[m:m+1],a[m:m+1])[0],atol=2e-6)
            with patch.object(dynamics,"SHARDS",2):
                dynamics.collect(root,manifest,3,1)
                marker=dynamics.trajectory_file(root,3,1).with_suffix(".json")
                record=json.loads(marker.read_text())
                record["design"]["train_sha256"]="different-training-data"
                dynamics.write_json(marker,record)
                with self.assertRaisesRegex(ValueError,"mixed collection"):
                    dynamics.data_bank(root,3)

    def test_windows_preserve_trajectory_and_omit_goal_step(self):
        data=dict(episode=np.repeat([0,1,2],8),validation=np.repeat([False,True,True],8),
                  terminal=np.tile([False]*7+[True],3))
        starts=dynamics.windows(data,4)
        self.assertEqual(set(starts),{8,9,10,11,16,17,18,19})
        feat=dynamics.Features(*dynamics.layouts())
        state=np.array([[[1.,1.,-.2,1.],[0.,.5,.6,.4]]],np.float32)
        a=np.zeros((1,2,2),np.float32)
        va,x,gate=feat(state,a)
        self.assertEqual((va.shape,x.shape,gate.shape),((1,2,4),(1,2,14),(1,2,1)))
        self.assertTrue(np.all((gate>=0)&(gate<=1)))
