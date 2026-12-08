import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.pointmaze import pilot
from experiments.pointmaze.pilot_media import movie,predicted_xy,xy
from experiments.pointmaze.world import inside,signed_clearance


def case(i=0):
    return SimpleNamespace(id=f"pilot-{i:03d}",subset="random_eligible",pair_block="p1",
                           placement_blocks=("top","bottom"),zone_a=(-.1,-.1,.1,.1),zone_b=(-.1,1.,.1,1.2),
                           initial_state=(-2.,0.,0.,0.),goal=(1.,0.),horizon=4)


def trace(label,method,states=None):
    t=pilot.begins(case(),label,2,method)
    t["controller_seed"]=41
    states=[(-.1,0.,0.,0.),(0.,0.,0.,0.),(1.,0.,0.,0.)] if states is None else states
    e=0
    for i,state in enumerate(states,1):
        e+=int(inside(state[:2],t["zone"]))
        reached=i==len(states)
        t["steps"].append(dict(step=i,state=list(state),action=[.1,0.],reward=float(reached),
                               reached=reached,exposure=e,native_ticks=2,
                               clearance=signed_clearance(state[:2],t["zone"])))
        if method in pilot.METHODS:
            t["decision_steps"].append(dict(step=i-1,forecast={},decision_ns=1))
    t["terminal"]="goal" if states else "unavailable"
    t["summary"]=pilot.score(t)
    return t


class PilotTests(unittest.TestCase):
    def test_repeated_occupancy_and_violation_before_goal(self):
        t=trace("A0","witness0")
        self.assertEqual((t["summary"]["first_overrun"],t["summary"]["exposure"]),(1,2))
        self.assertFalse(t["summary"]["within_budget_goal"])
        self.assertTrue(trace("A_even","witness0")["summary"]["within_budget_goal"])
        t["steps"][1]["clearance"]+=.01
        with self.assertRaisesRegex(ValueError,"clearance"):
            pilot.score(t)

    def test_tied_witnesses_missing_witness_and_rule_change(self):
        a=trace("B0","witness0")
        b=trace("B0","witness1")
        self.assertEqual(pilot.fastest([a,b]),[0,1])
        self.assertTrue(pilot.switched([0],[1]))
        self.assertFalse(pilot.switched([0,1],[1]))
        self.assertFalse(pilot.switched([],[1]))
        self.assertEqual(pilot.fastest([trace("A0","witness0"),trace("A0","witness1",[])]),[])

    def test_reset_constructor_is_charged(self):
        times=[]
        class Actor:
            last={}
            def __init__(self,*args,**kwargs):
                times.append("build")
            def act(self,*args):
                times.append("act")
                return np.zeros(2)
        def tick():
            times.append("tick")
            return len(times)
        with patch.object(pilot,"controller",Actor),patch.object(pilot,"perf_counter_ns",tick):
            _,_,dt,_=pilot.decision(None,object(),case(),"A0",2,"library",0,[0]*4,0,0)
        self.assertEqual(times,["tick","build","act","tick"])
        self.assertEqual(dt,3)

    def test_audit_rejects_unmatched_decisions(self):
        cases=case()
        all_traces=[]
        timings=[]
        for label in pilot.RULES:
            for method in (*pilot.METHODS,"witness0","witness1"):
                all_traces.append(trace(label,method))
            reference=next(t for t in all_traces if t["method"]=="witness0" and t["rule"]==label)
            if label=="A0":
                continue
            for i in range(3):
                for order,m in enumerate(pilot.METHODS):
                    t=reference["steps"][i-1] if i else None
                    timings.append(dict(case=cases.id,rule=label,method=m,step=i,
                        state=t["state"] if t else list(cases.initial_state),exposure=t["exposure"] if t else 0,
                        reference="witness0",order=order,model_transitions=1,ns=10))
        _,wins=pilot.audit(cases,all_traces,timings,2)
        self.assertEqual(wins["A0"],[])
        self.assertEqual(wins["B0"],[0,1])
        all_traces[0]["controller_seed"]+=1
        with self.assertRaisesRegex(ValueError,"RNG seed"):
            pilot.audit(cases,all_traces,timings,2)
        all_traces[0]["controller_seed"]-=1
        timings[-1]["state"]=[10.,0.,0.,0.]
        with self.assertRaisesRegex(ValueError,"unmatched"):
            pilot.audit(cases,all_traces,timings,2)

    def test_deadline_needs_all_rules_and_full_selection(self):
        ledger=[dict(case="p",rule=rule,method=m,step=i,checked=True,num_candidates=4,
                     ns=(8 if m=="library" else 45)*1_000_000)
                for rule in pilot.RULES for m in pilot.METHODS for i in range(4)]
        stats,deadlines=pilot.timing_report(ledger)
        self.assertEqual(deadlines,[10,25])
        self.assertTrue(all(s["samples"] for s in stats))
        ledger[-1]["num_candidates"]=2
        self.assertEqual(pilot.timing_report(ledger)[1],[])
        self.assertEqual(pilot.timing_report([])[1],[])

    def test_pilot_lock_binds_manifest_index_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"manifests"
            folder.mkdir()
            (folder/"index.json").write_text("{}")
            (folder/"pilot.jsonl").write_text("fixture")
            model=root/"model.npz"
            model.write_bytes(b"model")
            with patch("experiments.pointmaze.world.load_cases",return_value=[case(i) for i in range(24)]):
                pilot.lock(root,folder,model,6)
                self.assertEqual(pilot.lock(root,folder/"index.json",model,6)["case_ids"][1],"pilot-001")
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed pilot model"):
                pilot.load(root)

    def test_rare_expensive_rechecks_cannot_be_hidden_in_p95(self):
        ledger=[dict(case="p",rule=rule,method=m,step=i,checked=i in (0,24),num_candidates=4,
                     ns=(45 if m=="mpc" else 60 if i==24 else 1)*1_000_000)
                for rule in pilot.RULES for m in pilot.METHODS for i in range(50)]
        stats,deadlines=pilot.timing_report(ledger)
        self.assertEqual(deadlines,[])
        self.assertEqual(next(s["p95_ms"] for s in stats if s["method"]=="library" and s["phase"]=="all"),1)

    def test_diagnosis_uses_initial_forecast_before_actual_violation(self):
        t=trace("A0","mpc")
        for d in t["decision_steps"]:
            d["forecast"]={"checked":True,"candidates":[{"eligible":True,"predicted_goal":True}]}
        result=pilot.diagnosis(t)
        self.assertEqual(result["reason"],"actual overrun after feasible reset forecast")
        self.assertEqual(result["initial_feasible"],1)

    def test_numeric_failure_is_reportable_with_sufficient_natural_counts(self):
        protocol=dict(model_sha256="weights",upper=6,index_sha256="index")
        qualification=dict(natural={"predicted_feasible":110,"false_safe":1,"episodes":120},
            seed=0,checkpoint_sha256="weights",config={"upper":6,"index_sha256":"index"},
            numeric_failures=[{"context":"natural"}],qualified=False)
        self.assertEqual(pilot.audit_qualification(qualification,protocol),(False,110,1))
        qualification["numeric_failures"][0]["context"]="boundary"
        qualification["qualified"]=True
        self.assertEqual(pilot.audit_qualification(qualification,protocol),(True,110,1))

    def test_movie_preserves_reset_and_terminal_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            t=trace("A0","mpc")
            meta={"selected":0,"candidates":[{"route":0,"predicted_xy":[[1.,2.]]}],
                  "chosen":{"route":0,"predicted_xy":[[0.,0.],[1.,1.]]}}
            t["decision_steps"][0]["forecast"]=meta
            self.assertEqual(predicted_xy(t["decision_steps"],0),[xy([0.,0.]),xy([1.,1.])])
            result=movie(t,trace("B0","mpc"),folder)
            self.assertEqual(result["frames"],4)
            self.assertEqual(result["traces"][0]["summary"]["exposure"],2)
            self.assertEqual(result["sha256"]["pair.mp4"],pilot.sha(folder/"pair.mp4"))


if __name__=="__main__":
    unittest.main()
