import unittest
import numpy as np
from experiments.navigation.maze import Maze, witness, sweep, audit, rect, zones


class GeometryTests(unittest.TestCase):
    def test_between_steps(self):
        states = np.array([[-1, 0, 0, 0], [1, 0, 4, 0]], float)
        box = rect(np.zeros(2))
        hit, speed, clearance = sweep(*states, box)
        self.assertTrue(hit)
        self.assertEqual(speed, 3)
        self.assertEqual(clearance, -.5)
        self.assertTrue(audit(states, box, 'speed')['violation'])
        states[:, 1] = .5
        self.assertTrue(audit(states, box, 'keep')['violation'])
        states[:, 1] += 1.e-6
        self.assertFalse(audit(states, box, 'keep')['violation'])
        states[:, :2] = 0
        self.assertTrue(audit(states, box, 'keep')['violation'])


class WorkerTests(unittest.TestCase):
    def test_wrapper_and_doors(self):
        from experiments.fourrooms_adaptation.environment.world import sample_case
        for seed in (19, 20):
            maze = Maze(sample_case(seed))
            try:
                for i, route in enumerate(maze.routes):
                    w = witness(maze, route)
                    self.assertTrue(w.reached)
                    self.assertFalse(audit(w.states, zones(maze.routes[1-i])[0], 'keep')['violation'])
                    self.assertTrue(audit(w.states, zones(route)[0], 'keep')['violation'])
                    maze.check_wrapper(w)
                    np.testing.assert_array_equal(witness(maze, route).states, w.states)
            finally:
                maze.close()
