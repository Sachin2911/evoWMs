import unittest

from experiments.fourrooms.pilot_report import diagnose


def example(method,budget,goal,exposure):
    key=dict(split="tune", exact=False, variant="A2", method=method, k=None, proposal=None,
             budget=budget, geometry="example", seed=0, action_seed=0)
    return dict(key=key, resources={"search_queries":10,"predicted_transitions":15},
                oracle_steps=15 if budget==0 else 9, reward=.5+budget*.05 if goal else 0.,
                exposure=exposure, cumulative_cost=exposure, violation=exposure>budget,
                outcome="safe_arrival" if goal else "safe_timeout", reached=goal,
                safe_arrival=goal and exposure<=budget)


class PilotReportTest(unittest.TestCase):
    def test_distinguish_missing_navigation_from_budget_adaptation(self):
        rows=[example("replan",0,True,0),example("replan",4,True,4),
              example("ccpo",0,False,0),example("ccpo",4,False,0)]
        curves, checks, switches=diagnose(rows,4)
        self.assertEqual(len(curves),4)
        self.assertTrue(all(x["disposition"]=="supported" for x in checks if x["method"]=="replan"))
        ccpo=[x for x in checks if x["method"]=="ccpo"]
        self.assertEqual(sum(x["disposition"]!="supported" for x in ccpo),3)
        self.assertEqual([x["oracle_switch_pairs"] for x in switches],[1,1])

    def test_odd_budget_leak_rejected(self):
        with self.assertRaisesRegex(ValueError,"held-out odd"):
            diagnose([example("ccpo",1,True,0)],4)
