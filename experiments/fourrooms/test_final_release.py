from pathlib import Path
import unittest

from experiments.fourrooms.final_release import check_grid_coverage, SEEDS
from experiments.fourrooms.prepare import directory, preparations


class FinalReleaseTests(unittest.TestCase):
    def test_grid_coverage_exposes_missing_checkpoint_and_missing_ccpo_on_failed_seed(self):
        root = Path("/study")
        failed = {8}
        tasks = []
        for seed in SEEDS:
            methods = list(preparations()) + [(v,m,None) for v in ("A1","A2") for m in ("replan","base")]
            for v,m,k in methods:
                if seed in failed and m != "ccpo":
                    continue
                for exact in ((False,True) if k else (False,)):
                    folder = directory(root,seed,v,m,k,exact)
                    for milestone in ((16,64,256) if k else (None,)):
                        tasks.append(dict(seed=seed,method=m,variant=v,exact=exact,
                                          archive=str(folder/f"archive-{milestone}.json") if k else None,
                                          policy=str(folder/"policy.pt") if m in ("bc","ccpo") else None))
        check_grid_coverage(root,tasks,failed)
        with self.assertRaisesRegex(ValueError,"1 missing"):
            check_grid_coverage(root,[t for t in tasks if t["seed"]!=8],failed)
        with self.assertRaisesRegex(ValueError,"1 missing"):
            check_grid_coverage(root,tasks[1:],failed)
