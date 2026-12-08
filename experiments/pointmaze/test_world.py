import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.pointmaze.cases import generate, placement_split
from experiments.pointmaze.routes import EDGES,geometric_routes,pack_routes,route_library,track_batch,weighted_route,witness_routes
from experiments.pointmaze.world import GOAL_RADIUS,Simulator,cell_xy,inside,load_cases,signed_clearance,xy_cell

class PointMazeWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.folder=Path(cls.tmp.name)/"cases"
        cls.counts={"train":4,"pilot":6,"qual":4,"test":4}
        cls.index=generate(cls.folder,cls.counts,301,200)
        cls.bank={s:load_cases(cls.folder,s) for s in cls.counts}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_split_precedes_offsets_and_bank_is_repeatable(self):
        pairs,placements={},{}
        for split,cases in self.bank.items():
            self.assertEqual(len(cases),self.counts[split])
            for case in cases:
                self.assertEqual(pairs.setdefault(case.pair_block,split),split)
                self.assertEqual(xy_cell(case.initial_state),case.start_cell)
                self.assertEqual(xy_cell(case.goal),case.goal_cell)
                for z,block,path in zip((case.zone_a,case.zone_b),case.placement_blocks,case.witness_paths):
                    self.assertEqual(placements.setdefault(block,split),split)
                    self.assertFalse(inside(case.initial_state,z) or inside(case.goal,z))
                    self.assertEqual(path[0],case.start_cell)
                    self.assertEqual(path[-1],case.goal_cell)
                    self.assertEqual(len(path),len(set(path)))
                    anchor=xy_cell(((z[0]+z[2])/2,(z[1]+z[3])/2))
                    self.assertIn(anchor,path)
                    self.assertEqual(placement_split(anchor),split)
        other=Path(self.tmp.name)/"replica"
        self.assertEqual(generate(other,self.counts,301,200),self.index)
        self.assertEqual(generate(self.folder,self.counts,301,200),self.index)

    def test_closed_zone_sampled_cost_and_native_last_step_goal(self):
        zone=(-1.,-1.,1.,1.)
        self.assertTrue(inside((1.,1.),zone))
        self.assertFalse(inside((1.00001,1.),zone))
        self.assertEqual(signed_clearance((1.,0.),zone),0.)
        self.assertLess(signed_clearance((0.,0.),zone),0.)
        self.assertAlmostEqual(signed_clearance((2.,2.),zone),np.sqrt(2))
        case=self.bank["pilot"][0]
        sim=Simulator(case)
        try:
            self.assertEqual(sim.repeat,10)
            xy=sim.state[:2]
            stationary=(xy[0]-.01,xy[1]-.01,xy[0]+.01,xy[1]+.01)
            self.assertEqual(sum(inside(sim.step([0.,0.]).state,stationary) for _ in range(3)),3)
            sim.elapsed=case.horizon-1
            self.assertTrue(sim.step([0.,0.]).timeout)
            with self.assertRaises(RuntimeError):
                sim.step([0.,0.])
            sim.reset(case)
            sim.env.unwrapped.point_env.set_state(np.asarray(case.goal),np.zeros(2))
            sim.elapsed=case.horizon-1
            last=sim.step([0.,0.])
            self.assertTrue(last.reached)
            self.assertFalse(last.timeout)
            self.assertEqual(last.native_steps,1)
            self.assertLessEqual(np.linalg.norm(last.state[:2]-case.goal),GOAL_RADIUS)
        finally:
            sim.close()

    def test_mujoco_intervention_replay_and_batch_route_execution(self):
        case=self.bank["pilot"][0]
        sim=Simulator(case)
        try:
            actions=[[.7,-.2],[.1,.4],[-.2,-.7]]*3
            first=[sim.step(a).state for a in actions]
            self.assertTrue(np.array_equal(sim.reset(case),case.initial_state))
            repeat=[sim.step(a).state for a in actions]
            np.testing.assert_array_equal(first,repeat)
            library=route_library(case,k=4)
            self.assertEqual(len(library.routes)+library.missing,4)
            self.assertEqual(len({r.cells for r in library.routes}),len(library.routes))
            self.assertEqual(library.duplicates,0)
            self.assertEqual(weighted_route(case,np.ones(len(EDGES))),geometric_routes(case)[0])
            routes=witness_routes(case)
            points,lengths=pack_routes(routes)
            states=np.tile(case.initial_state,(2,1))
            controls,cursors=track_batch(states,points,lengths,[0,0])
            for i in range(2):
                a,ix=track_batch(states[i:i+1],points[i:i+1],lengths[i:i+1],[0])
                np.testing.assert_allclose(controls[i],a[0])
                self.assertEqual(cursors[i],ix[0])
                self.assertLessEqual(np.max(np.abs(a)),1)
        finally:
            sim.close()

if __name__=="__main__":
    unittest.main()
