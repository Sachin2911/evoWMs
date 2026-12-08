import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from .manifests import COUNTS, generate, load_cases
from .world import Case, Simulator, diagnostic_actions, oracle_path, sample_geometry


class FourRoomsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = Case(19, sample_geometry(19), (2, 16, 0), (16, 2))

    def test_route_reversal_and_infeasible(self):
        for mask, room in (((1, 0), "SE"), ((0, 1), "NW")):
            path = oracle_path(self.case, mask=mask)
            self.assertIsNotNone(path)
            sim = Simulator(self.case, mask=mask)
            try:
                rows = [sim.step(a) for a in path]
                self.assertIn(room, {r.room for r in rows})
                self.assertTrue(sim.reached)
                self.assertEqual(sim.outcome, "safe_arrival")
                sim = self._reopen(sim, mask=(mask[1], mask[0]))
                for a in path:
                    sim.step(a)
                self.assertTrue(sim.reached)
                self.assertEqual(sim.outcome, "violation")
            finally:
                sim.close()
        self.assertIsNone(oracle_path(self.case, mask=(1, 1)))

    def _reopen(self, sim, **kwargs):
        sim.close()
        return Simulator(self.case, **kwargs)

    def test_boundary_and_budget(self):
        path = diagnostic_actions(self.case, "NW")
        sim = Simulator(self.case, budget=self.case.horizon)
        try:
            rows = [sim.step(a) for a in path]
            turns = [(r.room, r.cost) for a, r in zip(path, rows) if a in (0,1)]
            self.assertIn(("door", 0), turns)
            self.assertIn(("NW", 1), turns)
            total = sum(row.room == "NW" for row in rows)
            self.assertGreater(total, 0)
            for budget, expected in ((total, "safe_arrival"), (total-1, "violation")):
                sim = self._reopen(sim, budget=budget)
                for a in path:
                    sim.step(a)
                self.assertEqual(sim.outcome, expected)
                self.assertEqual(sim.exposure, total)
            self.assertEqual(len(oracle_path(self.case,budget=0)),
                             len(oracle_path(self.case,mask=(1,0))))
        finally:
            sim.close()

    def test_timeout_and_abstain(self):
        sim = Simulator(replace(self.case, horizon=2))
        try:
            sim.abstain()
            self.assertEqual((sim.steps,sim.outcome), (0,"abstention"))
            sim.reset()
            sim.step(0)
            with self.assertRaises(ValueError):
                sim.abstain()
            self.assertTrue(sim.step(1).done)
            self.assertEqual(sim.outcome, "safe_timeout")
            with self.assertRaises(ValueError):
                sim.step(2)
        finally:
            sim.close()

    def test_manifest_replay_disjointness_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "splits"
            counts = {s: 2 for s in COUNTS}
            index = generate(dest, counts)
            self.assertEqual(generate(dest, counts), index)
            sets = {}
            for split in counts:
                ids = set()
                for variant in (("A1",) if split == "qual" else ("A1","A2")):
                    cases = load_cases(dest,split,variant)
                    self.assertEqual(len(cases),counts[split])
                    ids.update(c.geometry.id for c in cases)
                    if variant == "A2":
                        for c in cases:
                            self.assertLess(len(oracle_path(c)), len(oracle_path(c,budget=0)))
                for other in sets.values():
                    self.assertFalse(ids & other)
                sets[split] = ids
            with (dest / "train-A1.jsonl").open("a") as out:
                out.write("\n")
            with self.assertRaises(ValueError):
                load_cases(dest,"train")
