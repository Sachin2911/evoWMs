import unittest
from types import SimpleNamespace

import numpy as np

from experiments.pointmaze.diagnose import open_loop


class BasedOnActions:
    size=2

    def step(self,state,action):
        nxt=state.copy()
        nxt[:,:,:2]+=action
        nxt[1,:,0]+=.2
        return nxt


class DiagnosisTests(unittest.TestCase):
    def test_observed_action_replay_counts_only_before_predicted_goal(self):
        case=SimpleNamespace(initial_state=(0.,0.,0.,0.),goal=(1.,0.))
        steps=[dict(action=[1.,0.],state=[1.,0.,0.,0.],exposure=1),
               dict(action=[0.,0.],state=[1.,0.,0.,0.],exposure=2)]
        result=open_loop(BasedOnActions(),case,dict(zone=[0.,-1.,2.,1.],steps=steps))
        self.assertEqual(result[-1]["member_exposure"],[1,1])
        self.assertEqual(result[-1]["member_arrival"],[1,1])
        self.assertAlmostEqual(result[0]["position_error_mean"],.1,places=6)
