import unittest
import numpy as np

from experiments.fourrooms.archive import bin_id, quality, retain


class ArchiveTests(unittest.TestCase):
    def test_complementarity(self):
        a = dict(lengths=[10,101])
        b = dict(lengths=[101,15])
        slower = dict(lengths=[12,101])
        rng = np.random.default_rng(1)
        self.assertEqual(retain([a,slower], b, 2, rng), [a,b])
        self.assertEqual(quality([a,b]), (2,-25))
        self.assertEqual(retain([a], slower, 1, rng), [a])

    def test_descriptor_boundary(self):
        edges = (.4,3.)
        for x,y,cell in ((.3,2.,0),(.3,3.,1),(.4,2.,2),(.4,3.,3)):
            self.assertEqual(bin_id(dict(nw_fraction=x,mean_exposure=y), edges), cell)
