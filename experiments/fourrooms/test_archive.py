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

    def test_interruption_resumes_same_members_and_scores(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from experiments.fourrooms.archive import build
        from experiments.fourrooms.world import Case, Geometry
        class Frozen:
            def successor(self, geom, pose, action):
                return pose
        case = Case(1, Geometry(("#####","#...#","#####")), (1,1,0),(3,1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"index.json").write_text("{}")
            args = SimpleNamespace(manifest=root,checkpoint=root/"index.json",output=root/"resume",
                                   variant="A1",method="evolution",k=4,seed=1,proposals=16,
                                   upper_budget=2,exact=False)
            from experiments.fourrooms import archive
            real_score = archive.score
            seen = 0
            def interrupt(*inputs):
                nonlocal seen
                seen += 1
                if seen == 11:
                    raise InterruptedError()
                return real_score(*inputs)
            with patch.object(archive, "load_cases", return_value=[case]), patch.object(archive, "load_model", return_value=Frozen()):
                with patch.object(archive,"score",side_effect=interrupt), self.assertRaises(InterruptedError):
                    build(args)
                build(args)
                resumed = json.loads((args.output/"archive-16.json").read_text())
                args.output = root/"control"
                build(args)
                control = json.loads((args.output/"archive-16.json").read_text())
                for key in ("members","history","calls","rng"):
                    self.assertEqual(resumed[key],control[key])
