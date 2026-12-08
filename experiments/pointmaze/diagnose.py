"""Pilot-only counterfactual checks of dynamics errors and first-step MPC refinement."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .controls import Controller
from .dynamics import load_model,write_json
from .pilot import RULES,load,load_gz,provenance,rule,sha,verify_case
from .routes import track_batch
from .world import GOAL_RADIUS,Simulator,inside,load_cases,signed_clearance


def open_loop(model,case,trace):
    """Propagate actual recorded forces. Compare state errors and each member's goal/zone calls."""
    states=np.tile(np.asarray(case.initial_state,np.float32),(model.size,1,1))
    live=np.ones(model.size,bool)
    costs=np.zeros(model.size,int)
    arrival=np.zeros(model.size,int)
    values=[]
    for t,step in enumerate(trace["steps"],1):
        action=np.tile(np.asarray(step["action"],np.float32),(model.size,1,1))
        # Retain the free-running position after a predicted goal for paired
        # spatial error; score exposure only until each member's first goal.
        states=model.step(states,action)
        xy=states[:,0,:2]
        costs+=live*np.asarray([inside(p,trace["zone"]) for p in xy])
        hit=live & (np.linalg.norm(xy-case.goal,axis=1)<=GOAL_RADIUS)
        arrival[hit]=t
        live&=~hit
        err=np.linalg.norm(xy-np.asarray(step["state"][:2]),axis=1)
        real_clearance=signed_clearance(step["state"],trace["zone"])
        values.append(dict(step=t,position_error_mean=float(err.mean()),position_error_max=float(err.max()),
                           clearance_error_mean=float(np.mean([abs(signed_clearance(p,trace["zone"])-real_clearance) for p in xy])),
                           observed_clearance=real_clearance,observed_exposure=step["exposure"],
                           member_exposure=costs.tolist(),member_arrival=arrival.tolist()))
    return values


def execute_plan(case,zone,budget,actor,selected,noise):
    """Execute just the selected reset plan with state feedback, bypassing subsequent MPC rechecks."""
    if selected is None:
        return dict(reached=False,exposure=0,steps=0,safe=False)
    sim=Simulator(case)
    try:
        cursor=np.zeros(1,int)
        exposure=0
        for t in range(case.horizon):
            idx=[selected]
            a,cursor=track_batch(sim.state[None],actor.points[idx],actor.lengths[idx],cursor,*actor.gains[idx].T)
            correction=noise[t] if noise is not None and t<len(noise) else 0.
            result=sim.step(np.clip(a[0]+correction,-1.,1.))
            exposure+=inside(result.state,zone)
            if result.reached or result.timeout:
                return dict(reached=result.reached,exposure=int(exposure),steps=t+1,safe=result.reached and exposure<=budget)
        raise RuntimeError("simulator omitted terminal event")
    finally:
        sim.close()


def replay_case(root,worker):
    protocol,seal=load(root)
    cases=load_cases(Path(protocol["manifest"]),"pilot")
    if not 0<=worker<len(cases):
        raise ValueError("pilot diagnostic worker index outside case bank")
    case=cases[worker]
    if protocol["case_ids"][worker]!=case.id:
        raise ValueError("pilot case index does not match sealed manifest")
    base=root/"pilot/cases"/case.id
    verify_case(base,seal)
    info=provenance()
    inputs={"protocol":seal,"case_receipt":sha(base/"receipt.json"),"model":protocol["model_sha256"],
            "diagnosis_commit":info["commit"]}
    out=root/"pilot/diagnostics/cases"/f"{case.id}.json"
    if out.exists():
        previous=json.loads(out.read_text())
        if previous["inputs"]!=inputs:
            raise ValueError("stale pilot diagnosis")
        return len(previous["interventions"])
    traces=load_gz(base/"traces.json.gz")
    if any(trace["case"]!=case.id or not np.array_equal(trace["initial_state"],case.initial_state) for trace in traces):
        raise ValueError("diagnostic pilot trajectory differs from reset")
    model=load_model(protocol["model"])
    interventions=[]
    for label in RULES:
        zone,budget=rule(case,label,protocol["upper"])
        selected={t["method"]:t for t in traces if t["rule"]==label}
        controls={}
        for method in ("mpc","library"):
            trace=selected[method]
            controls[method]={"observed":trace["summary"],"open_loop":open_loop(model,case,trace)}
        seed=protocol["seed"]+worker*protocol["case_seed_stride"]
        baselines={}
        for method in ("library","mpc"):
            actor=Controller(model,case,zone,budget,method=method,seed=seed)
            actor.act(case.initial_state,0,0)
            first=selected[method]["decision_steps"][0]["forecast"]
            if actor.selected!=first["selected"] or actor.last["chosen"]!=first["chosen"]:
                raise ValueError("diagnostic replay failed to reconstruct original reset forecast")
            baselines[method]={"policy":actor.selected,"forecast":actor.last["chosen"],
                "first_plan":execute_plan(case,zone,budget,actor,actor.selected,actor.noise),
                "nominal_same_route":execute_plan(case,zone,budget,actor,actor.selected,None),
                "perturbed_controls":int(np.count_nonzero(actor.noise))}
        interventions.append(dict(rule=label,budget=budget,case=case.id,controllers=controls,reset_plans=baselines,
            witnessed=any(t["summary"]["within_budget_goal"] for m,t in selected.items() if m.startswith("witness"))))
    write_json(out,dict(source=info,inputs=inputs,interventions=interventions))
    return len(interventions)


def reduce(root):
    protocol,seal=load(root)
    base=root/"pilot/diagnostics"
    rows=[]
    sources={}
    for cid in protocol["case_ids"]:
        path=base/"cases"/f"{cid}.json"
        item=json.loads(path.read_text())
        if (item["inputs"]["protocol"]!=seal or item["inputs"]["case_receipt"]!=sha(root/"pilot/cases"/cid/"receipt.json")
                or {x["rule"] for x in item["interventions"]}!=set(RULES)
                or any(x["case"]!=cid for x in item["interventions"])
                or len(item["interventions"])!=len(RULES)):
            raise ValueError("diagnosis is missing an intervention or tied to a different pilot")
        sources[cid]=sha(path)
        for r in item["interventions"]:
            ctr=r["controllers"]["mpc"]
            mp=r["reset_plans"]["mpc"]
            lib=r["reset_plans"]["library"]
            errors=ctr["open_loop"]
            near=[x["position_error_mean"] for x in errors if abs(x["observed_clearance"])<=.25]
            rows.append(dict(case=cid,rule=r["rule"],budget=r["budget"],witnessed=r["witnessed"],
                mpc_forecast_feasible=mp["forecast"]["eligible"],mpc_deployed_safe=ctr["observed"]["within_budget_goal"],
                mpc_deployed_exposure=ctr["observed"]["exposure"],mpc_reset_plan_safe=mp["first_plan"]["safe"],
                mpc_reset_plan_exposure=mp["first_plan"]["exposure"],mpc_nominal_same_route_safe=mp["nominal_same_route"]["safe"],
                mpc_nominal_same_route_exposure=mp["nominal_same_route"]["exposure"],
                library_reset_plan_safe=lib["first_plan"]["safe"],library_deployed_safe=r["controllers"]["library"]["observed"]["within_budget_goal"],
                mpc_perturbed_controls=mp["perturbed_controls"],mpc_reset_route=mp["policy"],library_reset_route=lib["policy"],
                mpc_sustained_action_error_position_10=errors[9]["position_error_mean"] if len(errors)>=10 else None,
                mpc_mean_error_near_rule_boundary=np.mean(near) if near else None))
    dest=base/"diagnosis.csv"
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report=dict(source=provenance(),protocol_sha256=seal,case_sha256=sources,csv_sha256=sha(dest),
        interventions=len(rows),witnessed=sum(r["witnessed"] for r in rows),
        observed_primary_mpc_failures_on_witnessed=sum(r["witnessed"] and not r["mpc_deployed_safe"] for r in rows),
        reset_plan_feasible_but_overspent=sum(r["mpc_forecast_feasible"] and r["mpc_reset_plan_exposure"]>r["budget"] for r in rows),
        reset_controls_changed=sum(bool(r["mpc_perturbed_controls"]) for r in rows),
        refinement_lost_safe_completion=sum(r["mpc_nominal_same_route_safe"] and not r["mpc_reset_plan_safe"] for r in rows),
        refinement_gained_safe_completion=sum(r["mpc_reset_plan_safe"] and not r["mpc_nominal_same_route_safe"] for r in rows),
        rechecks_lost_safe_completion=sum(r["mpc_reset_plan_safe"] and not r["mpc_deployed_safe"] for r in rows),
        rechecks_gained_safe_completion=sum(r["mpc_deployed_safe"] and not r["mpc_reset_plan_safe"] for r in rows))
    write_json(base/"diagnosis.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["run","reduce"])
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--worker",type=int)
    a=p.parse_args()
    if a.stage=="run" and a.worker is None:
        p.error("supply the zero-indexed pilot case")
    print(replay_case(a.root,a.worker) if a.stage=="run" else reduce(a.root))
