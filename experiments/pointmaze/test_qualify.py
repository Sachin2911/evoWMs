import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pointmaze.cases import generate
from experiments.pointmaze.controls import Forecast
from experiments.pointmaze.qualify import audit_paths,classification,exposure,horizon_rows,passes,reduce,summary,worker


class ToyEnsemble:
    size=5
    def step(self,state,action):
        velocity=.72*state[:,:,2:]+1.15*action
        return np.concatenate((state[:,:,:2]+.1*velocity,velocity),axis=-1)


class QualificationTests(unittest.TestCase):
    def test_forecast_annotations_cannot_replace_first_goal_crossing(self):
        paths=np.array([[[[0.,0.]]],[[[.55,0.]]],[[[.55,0.]]]])
        audit_paths(paths,np.array([[1]]),[(0,0)],(1,0))
        with self.assertRaisesRegex(ValueError,"predicted arrival"):
            audit_paths(paths,np.array([[2]]),[(0,0)],(1,0))
        paths[2,0,0]=(.7,0)
        with self.assertRaisesRegex(ValueError,"continued"):
            audit_paths(paths,np.array([[1]]),[(0,0)],(1,0))

    def test_robust_feasibility_last_step_exposure_and_false_rejection(self):
        zone=(.45,-.2,.55,.2)
        paths=np.zeros((4,2,1,2))
        paths[:,0,0,0]=[0.,.5,.5,.5]
        paths[:,1,0,0]=[0.,.4,.5,.5]
        arrival=np.array([[1],[2]])
        np.testing.assert_array_equal(exposure(paths,arrival,zone),[[1],[1]])
        real={"states":np.asarray([[0.,0.,0.,0.],[.5,0.,0.,0.],[.5,0.,0.,0.]]),"reached":True}
        pred=Forecast(arrival,np.zeros((2,1)),paths,6)
        labels=classification([real],pred,[(paths,arrival)],zone,1)
        self.assertTrue(labels["predicted_feasible"])
        self.assertTrue(labels["false_safe"])
        self.assertFalse(labels["realized_safe_goal"])
        real["states"][:,0]=0.
        rejected=classification([real],pred,[(paths,arrival)],zone,0)
        self.assertTrue(rejected["false_rejection"])
        self.assertFalse(rejected["predicted_feasible"])
        stat=summary([{"A0":rejected,"A_even":labels}])
        self.assertEqual((stat["cases"],stat["episodes"],stat["predicted_feasible"],stat["false_safe"]),(1,2,1,1))

    def test_error_windows_and_gate_denominator(self):
        truth=np.array([[0,0,1,0],[.1,0,1,0],[.2,0,1,0]])
        result=horizon_rows(truth,truth[:,:2,None].transpose(0,2,1),(-1,-1,1,1),"fixed")
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["position_error"],0)
        self.assertEqual(result[0]["cv_position_error"],0)
        self.assertTrue(passes(dict(predicted_feasible=100,false_safe=5),[]))
        self.assertFalse(passes(dict(predicted_feasible=99,false_safe=0),[]))
        self.assertFalse(passes(dict(predicted_feasible=100,false_safe=6),[]))

    def test_worker_reduction_from_real_simulator_and_rejects_damaged_raw(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            manifest=root/"cases"
            generate(manifest,dict(train=0,pilot=0,qual=2,test=0),342,60)
            model=root/"models/seed-0/ensemble.npz"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"fixture checkpoint")
            with patch("experiments.pointmaze.qualify.load_model",return_value=ToyEnsemble()):
                first=worker(root,manifest,0,0,1,6)
                self.assertEqual(worker(root,manifest,0,0,1,6),first)
                report=reduce(root,manifest,0,1,6)
                self.assertFalse(report["qualified"])
                self.assertEqual(report["natural"]["cases"],1)
                self.assertEqual(report["natural"]["episodes"],3)
                self.assertEqual(report["boundary"]["attempted_cases"],2)
                self.assertEqual({v["mode"] for v in report["horizon_diagnostics"]},{"closed","fixed"})
                path=root/"qualification/seed-0/worker-000.jsonl.gz"
                path.write_bytes(path.read_bytes()+b"damage")
                with self.assertRaisesRegex(ValueError,"incompatible qualification shard"):
                    reduce(root,manifest,0,1,6)

if __name__=="__main__":
    unittest.main()
