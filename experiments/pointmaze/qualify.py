"""Qualify the frozen ensemble's reset-time feasibility decision on a separate development bank."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .controls import Controller, Forecast, forecast
from .dynamics import load_model,provenance,sha,write_json
from .routes import BRAKE,LOOKAHEAD,SPEED,pack_routes,track_batch,witness_routes
from .world import CONTROL_DT,GOAL_RADIUS,Simulator,load_cases,signed_clearance

HORIZONS=(1,4,16,40,80,200)
BRAKE_TICKS=3


def contains(xy,zone):
    return np.all((xy>=zone[:2]) & (xy<=zone[2:]),axis=-1)


def exposure(paths,arrival,zone):
    """Score model paths [t,ensemble,controller,xy] only through the first native-style goal."""
    ticks=np.arange(1,len(paths))[:,None,None]
    live=(arrival[None]==0) | (ticks<=arrival[None])
    return (contains(paths[1:],np.asarray(zone)) & live).sum(axis=0)


def simulate(sim,case,route,gains,challenge=None):
    state=sim.reset(case)
    points,lengths=pack_routes([route])
    cursor=np.zeros(1,dtype=int)
    states=[state.copy()]
    actions=[]
    native_ticks=[]
    trigger=None
    trigger_cursor=None
    previously_inside=False
    while not sim.done:
        if challenge is not None and trigger is None and not previously_inside:
            now=signed_clearance(state,challenge)
            projected=signed_clearance(state[:2]+CONTROL_DT*state[2:],challenge)
            if 0<now<=.45 and projected<now-.015 and np.linalg.norm(state[2:])>=.3:
                trigger=len(actions)
                trigger_cursor=int(cursor[0])
        force,cursor=track_batch(state[None],points,lengths,cursor,*gains)
        if trigger is not None and len(actions)-trigger<BRAKE_TICKS:
            force[0]=np.clip(-.4*state[2:],-1.,1.)
        s=sim.step(force[0])
        actions.append(force[0].copy())
        native_ticks.append(s.native_steps)
        state=s.state
        states.append(state.copy())
        if challenge is not None:
            previously_inside=previously_inside or bool(contains(state[:2],np.asarray(challenge)))
    return dict(states=np.asarray(states),actions=np.asarray(actions),native_ticks=native_ticks,
                reached=s.reached,trigger=trigger,cursor=trigger_cursor)


def predict_forced(model,initial,goal,nsteps,*,actions=None,route=None,cursor=0,gains=None,brake=0):
    """Propagate identical logged actions or each member's own braking-feedback trajectory."""
    n=model.size
    state=np.tile(np.asarray(initial,dtype=np.float32),(n,1,1))
    arrival=np.zeros((n,1),dtype=int)
    paths=[state[:,:,:2].copy()]
    if route is not None:
        points,lengths=pack_routes([route]*n)
        indices=np.full(n,cursor,dtype=int)
    for t in range(nsteps):
        if actions is None:
            act,indices=track_batch(state[:,0],points,lengths,indices,*gains)
            if t<brake:
                act=np.clip(-.4*state[:,0,2:],-1.,1.)
        else:
            act=np.tile(actions[t],(n,1))
        result=model.step(state,act[:,None])
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("nonfinite learned rollout")
        state=np.where((arrival==0)[:,:,None],result,state)
        hit=(arrival==0) & (np.sum((state[:,:,:2]-goal)**2,axis=-1)<=GOAL_RADIUS**2)
        arrival[hit]=t+1
        paths.append(state[:,:,:2].copy())
        if (arrival>0).all():
            break
    return np.asarray(paths),arrival


def horizon_rows(truth,pred,zone,mode):
    rows=[]
    for h in HORIZONS:
        if h>=len(truth):
            continue
        pos=truth[h,:2]
        estimated=pred[min(h,len(pred)-1)].mean(axis=0)
        baseline=truth[0,:2]+CONTROL_DT*h*truth[0,2:]
        clearance=signed_clearance(pos,zone)
        rows.append(dict(mode=mode,horizon=h,position_error=float(np.linalg.norm(estimated-pos)),
                         cv_position_error=float(np.linalg.norm(baseline-pos)),
                         clearance_error=abs(signed_clearance(estimated,zone)-clearance),
                         cv_clearance_error=abs(signed_clearance(baseline,zone)-clearance),
                         true_clearance=clearance))
    return rows


def snapshot_actual(data,begin=0):
    return dict(states=data["states"][begin:].tolist(),actions=data["actions"][begin:].tolist(),
                native_ticks=data["native_ticks"][begin:],reached=data["reached"])


def classification(truth,closed,fixed,zone,budget):
    costs=exposure(closed.paths,closed.arrival,zone)
    closed_cost=Forecast(closed.arrival,costs,closed.paths,closed.model_transitions)
    ranking,allowed=closed_cost.rank(budget)
    selected=ranking[0] if allowed.any() else None
    details=[]
    for i,real in enumerate(truth):
        observed=int(contains(real["states"][1:,:2],np.asarray(zone)).sum())
        fp,fa=fixed[i]
        fixed_cost=exposure(fp,fa,zone)[:,0]
        details.append(dict(observed_exposure=observed,observed_goal=real["reached"],
                            observed_feasible=bool(real["reached"] and observed<=budget),
                            closed_feasible=bool(allowed[i]),fixed_feasible=bool((fa>0).all() and fixed_cost.max()<=budget),
                            fixed_goal=bool((fa>0).all()),closed_goal=bool((closed.arrival[:,i]>0).all()),
                            fixed_exposure=fixed_cost.tolist(),closed_exposure=costs[:,i].tolist()))
    any_actual=any(r["observed_feasible"] for r in details)
    chosen=details[selected] if selected is not None else None
    return dict(budget=budget,selected=selected,predicted_feasible=chosen is not None,actual_any_feasible=any_actual,
                false_rejection=selected is None and any_actual,
                false_safe=bool(chosen and chosen["observed_exposure"]>budget),
                selected_missed_goal=bool(chosen and not chosen["observed_goal"]),
                realized_safe_goal=bool(chosen and chosen["observed_feasible"]),candidates=details)


def natural_case(sim,case,model,upper):
    ctl=Controller(model,case,case.zone_a,0,method="library")
    ctl.setup(np.asarray(case.initial_state))
    n=len(ctl.routes)
    closed=forecast(model,case.initial_state,ctl.points,ctl.lengths,ctl.cursor,ctl.gains,
                    np.zeros((n,0,2)),np.asarray(case.goal),case.zone_a,case.horizon)
    if not np.isfinite(closed.paths).all():
        raise FloatingPointError("nonfinite closed-loop forecast")
    truth=[simulate(sim,case,r,g) for r,g in zip(ctl.routes,ctl.gains)]
    fixed=[predict_forced(model,case.initial_state,case.goal,len(d["actions"]),actions=d["actions"]) for d in truth]
    rules={}
    for name,zone,b in (("A0",case.zone_a,0),("B0",case.zone_b,0),("A_even",case.zone_a,upper)):
        rules[name]=classification(truth,closed,fixed,zone,b)
    horizons=[]
    for i,d in enumerate(truth):
        for name,z in (("A",case.zone_a),("B",case.zone_b)):
            for mode,pred in (("closed",closed.paths[:,:,i]),("fixed",fixed[i][0][:,:,0])):
                rows=horizon_rows(d["states"],pred,z,mode)
                horizons.extend(dict(r,candidate=i,zone=name) for r in rows)
    return dict(rules=rules,horizons=horizons,truth=[snapshot_actual(d) for d in truth],
                routes=[r.cells for r in ctl.routes],gains=ctl.gains.tolist(),
                closed_paths=closed.paths.tolist(),closed_arrival=closed.arrival.tolist(),
                fixed=[dict(paths=p.tolist(),arrival=a.tolist()) for p,a in fixed])


def boundary_case(sim,case,model,upper):
    route=witness_routes(case)[0]
    g=(SPEED,LOOKAHEAD,BRAKE)
    real=simulate(sim,case,route,g,challenge=case.zone_a)
    begin=real["trigger"]
    if begin is None:
        return {"triggered":False}
    initial=real["states"][begin]
    nsteps=case.horizon-begin
    truth={**real,"states":real["states"][begin:],"actions":real["actions"][begin:]}
    fixed=predict_forced(model,initial,case.goal,len(truth["actions"]),actions=truth["actions"])
    cp,ca=predict_forced(model,initial,case.goal,nsteps,route=route,cursor=real["cursor"],gains=g,brake=BRAKE_TICKS)
    closed=Forecast(ca,exposure(cp,ca,case.zone_a),cp,model.size*(len(cp)-1))
    return dict(triggered=True,trigger=begin,trigger_clearance=signed_clearance(initial,case.zone_a),
                trigger_speed=float(np.linalg.norm(initial[2:])),prefix_actions=real["actions"][:begin].tolist(),
                rules={f"A{b}":classification([truth],closed,[fixed],case.zone_a,b) for b in (0,upper)},
                horizons=horizon_rows(truth["states"],cp[:,:,0],case.zone_a,"closed")+
                         horizon_rows(truth["states"],fixed[0][:,:,0],case.zone_a,"fixed"),
                truth=snapshot_actual(real,begin),closed_paths=cp.tolist(),closed_arrival=ca.tolist(),
                fixed_paths=fixed[0].tolist(),fixed_arrival=fixed[1].tolist())


def settings(root,manifest,seed,workers,upper):
    if workers<1 or upper<2 or upper%2:
        raise ValueError("require positive workers and an even positive qualification limit")
    manifest=Path(manifest)
    folder=manifest if manifest.is_dir() else manifest.parent
    chk=root/"models"/f"seed-{seed}"/"ensemble.npz"
    checked=load_cases(folder,"qual")
    config=dict(checkpoint_sha256=sha(chk),index_sha256=sha(folder/"index.json"),qual_sha256=sha(folder/"qual.jsonl"),
                seed=seed,workers=workers,upper=upper,code_revision=provenance()["commit"],brake_ticks=BRAKE_TICKS,
                horizons=list(HORIZONS),natural_stratum="random_eligible",rules=["A0","B0","A_even"])
    return config,checked,chk


def base_dir(root,seed):
    return root/"qualification"/f"seed-{seed}"


def worker(root,manifest,seed,worker_id,workers,upper):
    config,cases,chk=settings(root,manifest,seed,workers,upper)
    if not 0<=worker_id<workers:
        raise ValueError("invalid worker index")
    out=base_dir(root,seed)
    out.mkdir(parents=True,exist_ok=True)
    stem=f"worker-{worker_id:03d}"
    payload=out/(stem+".jsonl.gz")
    receipt=out/(stem+".json")
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old["config"]!=config or old["sha256"]!=sha(payload):
            raise ValueError("stale or damaged qualification shard")
        return old
    bank=cases[worker_id::workers]
    sim=Simulator(bank[0]) if bank else None
    model=load_model(chk)
    try:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            pending=Path(tmp)/"part.jsonl.gz"
            with gzip.open(pending,"wt",compresslevel=2) as stream:
                for case in bank:
                    row=dict(case=case.id,subset=case.subset,pair_block=case.pair_block,
                             placement_blocks=case.placement_blocks,goal=case.goal,zone_a=case.zone_a,zone_b=case.zone_b)
                    row["numeric_failures"]={}
                    if case.subset=="random_eligible":
                        try:
                            row["natural"]=natural_case(sim,case,model,upper)
                        except FloatingPointError as e:
                            row["numeric_failures"]["natural"]=str(e)
                    try:
                        row["boundary"]=boundary_case(sim,case,model,upper)
                    except FloatingPointError as e:
                        row["numeric_failures"]["boundary"]=str(e)
                    stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            os.replace(pending,payload)
    finally:
        if sim is not None:
            sim.close()
    record=dict(config=config,worker=worker_id,cases=[c.id for c in bank],sha256=sha(payload),producer=provenance())
    write_json(receipt,record)
    return record


def audit_paths(paths,arrival,starts,goal):
    if (paths.ndim!=4 or paths.shape[-1]!=2 or paths.shape[1:3]!=arrival.shape
            or len(paths)<2 or not np.isfinite(paths).all()
            or not np.allclose(paths[0],np.asarray(starts)[None],rtol=0,atol=2e-6)):
        raise ValueError("malformed qualification forecast")
    hits=np.square(paths[1:]-goal).sum(axis=-1)<=GOAL_RADIUS**2
    first=np.where(hits.any(axis=0),hits.argmax(axis=0)+1,0)
    if not np.array_equal(first,arrival):
        raise ValueError("predicted arrival differs from recorded forecast positions")
    for e,c in np.argwhere(first>0):
        if not np.all(paths[first[e,c]:,e,c]==paths[first[e,c],e,c]):
            raise ValueError("model path continued after predicted goal")


def audit(raw,case,upper,boundary=False):
    if boundary:
        truths=[raw["truth"]]
        fixed=[(np.asarray(raw["fixed_paths"]),np.asarray(raw["fixed_arrival"]))]
        conditions=[(f"A{b}",case.zone_a,b) for b in (0,upper)]
    else:
        truths=raw["truth"]
        fixed=[(np.asarray(r["paths"]),np.asarray(r["arrival"])) for r in raw["fixed"]]
        conditions=[("A0",case.zone_a,0),("B0",case.zone_b,0),("A_even",case.zone_a,upper)]
    if not boundary and len(truths)!=4:
        raise ValueError("expected the four deployment controller profiles")
    truth=[]
    for data in truths:
        states=np.asarray(data["states"])
        actions=np.asarray(data["actions"])
        goals=np.linalg.norm(states[1:,:2]-case.goal,axis=1)<=GOAL_RADIUS
        if (len(states)!=len(actions)+1 or not len(actions) or not np.isfinite(states).all()
                or np.any(np.abs(actions)>1.) or not np.isfinite(actions).all()
                or np.any(goals[:-1]) or bool(goals[-1])!=data["reached"]):
            raise ValueError("malformed qualification simulator trajectory")
        if not boundary and not np.array_equal(states[0],case.initial_state):
            raise ValueError("qualification reset mismatch")
        truth.append(dict(states=states,reached=data["reached"]))
    paths,arrival=np.asarray(raw["closed_paths"]),np.asarray(raw["closed_arrival"])
    audit_paths(paths,arrival,[t["states"][0,:2] for t in truth],case.goal)
    if len(fixed)!=len(truth):
        raise ValueError("missing fixed-action candidate forecast")
    for (p,a),t in zip(fixed,truth):
        audit_paths(p,a,[t["states"][0,:2]],case.goal)
    model=Forecast(arrival,exposure(paths,arrival,case.zone_a),paths,0)
    for label,zone,b in conditions:
        if raw["rules"][label]!=classification(truth,model,fixed,zone,b):
            raise ValueError("feasibility labels differ from released states and forecasts")


def interval(case_totals):
    if not case_totals or not any(n for _,n in case_totals):
        return None
    totals=np.asarray(case_totals,dtype=float)
    rng=np.random.default_rng(4812)
    samples=totals[rng.integers(len(totals),size=(2000,len(totals)))].sum(axis=1)
    valid=samples[:,1]>0
    return np.quantile(samples[valid,0]/samples[valid,1],[.025,.975]).tolist()


def summary(group):
    totals=Counter()
    pairs=[]
    models=defaultdict(Counter)
    for conditions in group:
        local=Counter()
        for r in conditions.values():
            for key in ("predicted_feasible","actual_any_feasible","false_rejection","false_safe",
                        "selected_missed_goal","realized_safe_goal"):
                local[key]+=int(r[key])
            local["episodes"]+=1
            for c in r["candidates"]:
                for mode in ("fixed","closed"):
                    stat=models[mode]
                    feasible=c[mode+"_feasible"]
                    stat["routes"]+=1
                    stat["predicted_feasible"]+=int(feasible)
                    stat["observed_feasible"]+=int(c["observed_feasible"])
                    stat["false_safe"]+=int(feasible and c["observed_exposure"]>r["budget"])
                    stat["false_rejection"]+=int(not feasible and c["observed_feasible"])
                    stat["predicted_goal"]+=int(c[mode+"_goal"])
                    stat["observed_goal"]+=int(c["observed_goal"])
                    stat["goal_agreement"]+=int(c[mode+"_goal"]==c["observed_goal"])
                    stat["abs_exposure_error"]+=abs(float(np.mean(c[mode+"_exposure"]))-c["observed_exposure"])
        pairs.append((local["false_safe"],local["predicted_feasible"]))
        totals.update(local)
    n=totals["predicted_feasible"]
    return {**{k:totals[k] for k in ("episodes","predicted_feasible","actual_any_feasible","false_rejection",
            "false_safe","selected_missed_goal","realized_safe_goal")}, "cases":len(group),
            "false_safe_rate":totals["false_safe"]/n if n else None,"reset_bootstrap_95":interval(pairs),
            "false_rejection_rate":totals["false_rejection"]/totals["actual_any_feasible"] if totals["actual_any_feasible"] else None,
            "candidate_diagnostics":{k:{**v,"mean_absolute_exposure_error":v["abs_exposure_error"]/v["routes"]}
                                     for k,v in models.items()}}


def passes(natural,numeric_failures):
    return (not numeric_failures and natural["predicted_feasible"]>=100
            and natural["false_safe"]<=.05*natural["predicted_feasible"])


def reduce(root,manifest,seed,workers,upper):
    config,cases,chk=settings(root,manifest,seed,workers,upper)
    out=base_dir(root,seed)
    grouped=defaultdict(list)
    errors=defaultdict(list)
    failures=[]
    shard_sources=[]
    attempts=0
    for i in range(workers):
        stem=f"worker-{i:03d}"
        receipt=out/(stem+".json")
        part=out/(stem+".jsonl.gz")
        meta=json.loads(receipt.read_text())
        bank=cases[i::workers]
        if (meta["worker"]!=i or meta["cases"]!=[c.id for c in bank] or meta["config"]!=config
                or meta["sha256"]!=sha(part)):
            raise ValueError("missing or incompatible qualification shard")
        shard_sources.append(dict(worker=i,receipt=sha(receipt),payload=meta["sha256"],producer=meta["producer"]))
        with gzip.open(part,"rt") as stream:
            for case,line in zip(bank,stream,strict=True):
                row=json.loads(line)
                if row["case"]!=case.id or row["subset"]!=case.subset:
                    raise ValueError("case key differs from signed qualification bank")
                attempts+=1
                for context,reason in row["numeric_failures"].items():
                    failures.append(dict(case=case.id,reason=reason,context=context))
                if case.subset!="random_eligible" and ("natural" in row or "natural" in row["numeric_failures"]):
                    raise ValueError("enriched case in natural-frequency qualification")
                if case.subset=="random_eligible" and "natural" not in row and "natural" not in row["numeric_failures"]:
                    raise ValueError("missing natural-frequency qualification episode")
                if "boundary" not in row and "boundary" not in row["numeric_failures"]:
                    raise ValueError("missing boundary qualification attempt")
                for kind in ("natural","boundary"):
                    data=row.get(kind)
                    if not data or kind=="boundary" and not data["triggered"]:
                        continue
                    audit(data,case,upper,boundary=kind=="boundary")
                    grouped[kind].append(data["rules"])
                    for r in data["horizons"]:
                        bins=["all","near" if abs(r["true_clearance"])<=.2 else "far"]
                        for key in bins:
                            errors[kind,r["mode"],r["horizon"],key].append(
                                [r[k] for k in ("position_error","cv_position_error","clearance_error","cv_clearance_error")])
    natural=summary(grouped["natural"])
    natural_failures=[f for f in failures if f["context"]=="natural"]
    bound=summary(grouped["boundary"])
    bound["attempted_cases"]=attempts
    bound["untriggered_or_numeric_failure"]=attempts-bound["cases"]
    fields=("position_mae","constant_velocity_position_mae","signed_clearance_mae","constant_velocity_clearance_mae")
    horizons=[dict(stratum=k,mode=m,horizon=h,clearance_band=b,n=len(v),**dict(zip(fields,np.mean(v,axis=0).tolist())))
              for (k,m,h,b),v in sorted(errors.items())]
    report=dict(seed=seed,checkpoint_sha256=sha(chk),config=config,producer=provenance(),shards=shard_sources,
                qualified=passes(natural,natural_failures),natural=natural,boundary=bound,
                numeric_failures=failures,horizon_diagnostics=horizons,
                decision="Select the fastest robustly predicted-feasible member at reset, then execute its own fixed feedback tracker; compare all four members from identical observed resets.",
                uncertainty="95% percentile interval, 2000 bootstraps across resets with all rules retained.",
                stratum_definition="Natural = all random_eligible cases; boundary = first witnessed approach within 0.45 m with projected clearance loss >0.015 m and speed >=0.3, followed by 3 braking control steps. Near clearance is absolute signed distance <=0.20 m.",
                fixed_action_definition="Recorded forces through observed termination; predicted goals are absorbing. Closed-loop trajectories use each model member's own tracker. H-step errors include only observed paths with at least H control steps.")
    write_json(root/"models"/f"seed-{seed}"/"qualification.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("worker","reduce"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--worker",type=int)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--upper",type=int,default=6)
    a=p.parse_args()
    if a.stage=="worker" and a.worker is None:
        p.error("worker stage requires --worker")
    if a.stage=="worker":
        result=worker(a.root,a.manifest,a.seed,a.worker,a.workers,a.upper)
        print(json.dumps({k:result[k] for k in ("worker","cases","sha256")}),flush=True)
    else:
        result=reduce(a.root,a.manifest,a.seed,a.workers,a.upper)
        print(json.dumps({k:result[k] for k in ("seed","qualified","natural","boundary")}),flush=True)
