import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.pointmaze.controls import Controller, Forecast, forecast
from experiments.pointmaze.routes import Library,Route,pack_routes


class ToyTransitions:
    size=5
    def step(self,s,a):
        v=.5*s[:,:,2:]+.5*a
        return np.concatenate((s[:,:,:2]+.2*v,v),axis=-1)


class ControlTests(unittest.TestCase):
    def test_goal_step_included_and_early_members_frozen(self):
        paths=np.zeros((3,5,2,2))
        f=Forecast(arrival=np.array([[1,2]]*5),exposure=np.array([[1,0]]*5),paths=paths,model_transitions=20)
        self.assertEqual(f.rank(0)[0],[1,0])
        self.assertEqual(f.rank(1)[0],[0,1])
        route=Route(((0,0),(0,1)),((0,0),(1,0)))
        p,l=pack_routes([route])
        f=forecast(ToyTransitions(),[0,0,0,0],p,l,[0],np.array([[2.2,.22,.4]]),
                   np.zeros((1,9,2)),np.array([1,0]),(-1,-1,2,2),40)
        self.assertTrue((f.arrival>0).all())
        np.testing.assert_array_equal(f.exposure,f.arrival)
        self.assertEqual(f.model_transitions,5*(len(f.paths)-1))

    def test_recurrent_mpc_and_library_share_four_seeds(self):
        r=Route(((0,0),(0,1)),((0,0),(1,0)))
        case=SimpleNamespace(initial_state=(0,0,0,0),goal=(1.,0.),horizon=40)
        with patch("experiments.pointmaze.controls.route_library",return_value=Library((r,),1,0,3)):
            lib=Controller(ToyTransitions(),case,(2,2,3,3),0,method="library")
            mpc=Controller(ToyTransitions(),case,(2,2,3,3),0,method="mpc",population=8,iterations=2)
            for ctrl in (lib,mpc):
                a=ctrl.act(case.initial_state,0,0)
                self.assertTrue(a is not None and (abs(a)<=1).all())
                self.assertEqual(ctrl.last["feedback_controllers"],4)
                self.assertEqual(ctrl.last["available_routes"],1)
                self.assertEqual(len({tuple(p.values())[1:] for p in ctrl.last["profiles"]}),4)
            self.assertEqual(lib.last["profiles"],mpc.last["profiles"])
            self.assertGreater(mpc.last["model_transitions"],lib.last["model_transitions"])
            lib.act(case.initial_state,0,1)
            self.assertFalse(lib.last["checked"])
            mpc.act(case.initial_state,0,4)
            self.assertTrue(mpc.last["checked"])
            self.assertEqual(len(mpc.last["candidates"]),7)  # four priors, shifted incumbent, two CEM batches
