import unittest
import tempfile
from pathlib import Path

from experiments.fourrooms.ccpo_pilot import audit_policy, choose
from experiments.fourrooms.train_policy import next_radius


class CCPOScheduleTests(unittest.TestCase):
    def test_reject_substitution_after_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base/"policy.pt"
            path.write_bytes(b"first")
            tasks = [{"policy":str(path)}]
            digest = audit_policy(tasks,base,{})
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"changed after training"):
                audit_policy(tasks,base,{"checkpoint_sha256":digest})

    def test_selection_and_original_tie(self):
        def score(name,excess,goals):
            return dict(candidate=name,endpoint_excess=excess,goal_rate=goals)
        scores = [score("original",0.,.25),score("long",.3,.99),score("progressive",0.,.50)]
        self.assertEqual(choose(scores)["candidate"],"progressive")
        scores[2]["goal_rate"] = .25
        self.assertEqual(choose(scores)["candidate"],"original")
        for i,item in enumerate(scores):
            item["endpoint_excess"] = [1.,.5,2.][i]
        self.assertEqual(choose(scores)["candidate"],"long")
        with self.assertRaisesRegex(ValueError,"three schedules"):
            choose(scores[:2])

    def test_mastery_uses_curriculum_origins_and_requires_three_rounds(self):
        def stats(radius,goals):
            counts = {"episodes":16,"goal_count":goals,"manifest_reset_episodes":4,"manifest_reset_goals":1}
            return {"curriculum_radius":radius,"rollouts_by_budget":{"0":counts}}
        self.assertEqual(next_radius([]),1)
        self.assertEqual(next_radius([stats(1,12)]*2),1)
        self.assertEqual(next_radius([stats(1,8)]*3),1)
        self.assertEqual(next_radius([stats(1,9)]*3),2)
        self.assertEqual(next_radius([stats(1,9)]*2+[stats(2,12)]),2)


if __name__=="__main__":
    unittest.main()
