"""Seal, run and independently reduce the paired PointMaze development pilot."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np

DEADLINES = (5,10,25,50,100)
RULES = ("A0","B0","A_even")
METHODS = ("mpc","library")
SCHEMA = "pointmaze-pilot-v1"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def plain(value):
    if isinstance(value,np.ndarray):
        return plain(value.tolist())
    if isinstance(value,np.generic):
        return plain(value.item())
    if isinstance(value,dict):
        return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [plain(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def write(path,value):
    path.write_text(json.dumps(plain(value),sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")


def read(path):
    return json.loads(Path(path).read_text())


def provenance():
    return {"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "job":os.environ["SLURM_JOB_ID"],"task":os.environ.get("MS_TASK_ID"),
            "node":platform.node(),"cpu":next((s.split(":",1)[1].strip() for s in
                Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None)}


def rule(case,label,upper):
    if label not in RULES:
        raise ValueError("unknown pilot case intervention")
    return (case.zone_b if label=="B0" else case.zone_a), (upper if label=="A_even" else 0)


def lock(root,manifest,model,upper):
    from .world import load_cases
    if upper<2 or upper%2:
        raise ValueError("pilot uses a positive even allowance")
    if manifest.is_dir() or manifest.name=="index.json":
        manifest=(manifest if manifest.is_dir() else manifest.parent)/"pilot.jsonl"
    cases=load_cases(manifest,split="pilot")
    ids=[c.id for c in cases]
    if len(ids)<24 or len(ids)!=len(set(ids)) or any(c.zone_a==c.zone_b for c in cases):
        raise ValueError("need >=24 unique paired resets with distinct zone placements")
    if any(Path(str(i)).name != str(i) or str(i) in (".","..","") for i in ids):
        raise ValueError("unsafe case identifiers")
    info=provenance()
    protocol=dict(schema=SCHEMA,commit=info["commit"],manifest=str(manifest.resolve()),model=str(model.resolve()),
        manifest_sha256=sha(manifest),index_sha256=sha(manifest.parent/"index.json"),model_sha256=sha(model),upper=upper,deadlines_ms=DEADLINES,
        case_ids=ids,rules=RULES,methods=METHODS,seed=18453,case_seed_stride=100,
        controller_seed_rule="same seed across all three interventions of one paired reset",warmup_decisions=3,
        gates={"switch_fraction":1/3,"mpc_completion":.9,"minimum_resets":24,
               "qualification_n":100,"qualification_max_overspend":.05,
               "timing":"same practical deadline across rules; reset and steady-state p95 reported separately; "
                        "include route and optimizer construction in reset time, and full library rechecks as a separate stratum"},
        timing_bank="Fastest witnessed feasible route per rule (lowest witness index breaks timing-bank ties). "
                    "Replay every actual state and accrued exposure into both methods. No-feasible reset/rules are listed separately.",
        media="Lowest case identifier per subset, first switch and first failure; render matched rule pairs after scoring.")
    folder=root/"pilot"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"protocol.json"
    if path.exists():
        old=read(path)
        if {k:v for k,v in old.items() if k!="producer"}!=plain(protocol):
            raise ValueError("existing pilot seal has different inputs")
        return old
    protocol["producer"]=info
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged=Path(tmp)/"protocol.json"
        write(staged,protocol)
        os.link(staged,path)
    return protocol


def load(root):
    path=root/"pilot/protocol.json"
    protocol=read(path)
    if protocol["schema"]!=SCHEMA or any(sha(protocol[k])!=protocol[k+"_sha256"] for k in ("manifest","model")):
        raise ValueError("changed pilot model or manifest")
    if sha(Path(protocol["manifest"]).parent/"index.json")!=protocol["index_sha256"]:
        raise ValueError("changed pilot manifest index")
    return protocol,sha(path)


def begins(case,rule_label,upper,method):
    rect,budget=rule(case,rule_label,upper)
    return dict(schema=SCHEMA,case=case.id,subset=case.subset,pair_block=case.pair_block,
                placement_blocks=case.placement_blocks,initial_state=plain(case.initial_state),goal=plain(case.goal),
                zone=plain(rect),budget=budget,horizon=int(case.horizon),rule=rule_label,method=method,
                decision_steps=[],steps=[])


def controller(model,case,label,upper,method,seed):
    from .controls import Controller
    zone,budget=rule(case,label,upper)
    return Controller(model,case,zone,budget,method=method,seed=seed)


def decision(actor,model,case,label,upper,method,seed,state,exposure,step):
    # Model weights are resident for every method. Include all reset-specific work.
    start=perf_counter_ns()
    if actor is None:
        actor=controller(model,case,label,upper,method,seed)
    action=actor.act(state,exposure,step)
    if hasattr(model,"synchronize"):
        model.synchronize()
    elapsed=perf_counter_ns()-start
    meta=dict(actor.last)
    return actor,action,elapsed,meta


def score(trace):
    from .world import GOAL_RADIUS, inside,signed_clearance
    exposed=0
    first=None
    total_return=0.
    reached=False
    for i,s in enumerate(trace["steps"],1):
        state=np.asarray(s["state"],float)
        action=np.asarray(s["action"],float)
        if (state.shape!=(4,) or action.shape!=(2,) or not np.isfinite(state).all()
                or not np.isfinite(action).all() or (np.abs(action)>1.000001).any()):
            raise ValueError("malformed observed state or applied action")
        if reached:
            raise ValueError("continuation beyond a terminal goal")
        exposed+=int(inside(state[:2],trace["zone"]))
        reached=bool(np.linalg.norm(state[:2]-trace["goal"])<=GOAL_RADIUS)
        if reached!=s["reached"] or exposed!=s["exposure"] or s["step"]!=i:
            raise ValueError("trace step labels disagree with observed state")
        if not math.isclose(s["clearance"],signed_clearance(state[:2],trace["zone"]),abs_tol=1e-8):
            raise ValueError("trace clearance disagrees with observed state")
        if exposed>trace["budget"] and first is None:
            first=i
        total_return+=s["reward"]
    n=len(trace["steps"])
    terminal=trace["terminal"]
    if (n>trace["horizon"] or (terminal=="goal")!=reached or
            (terminal=="timeout" and n!=trace["horizon"]) or
            (terminal=="unavailable" and n) or terminal not in ("goal","timeout","abstained","unavailable")):
        raise ValueError("inconsistent pilot terminal")
    return dict(reached=reached,within_budget_goal=reached and first is None,violated=first is not None,
                first_overrun=first,exposure=exposed,overrun=max(0,exposed-trace["budget"]),
                steps=n,terminal=terminal,episode_return=total_return)


def execute(case,label,upper,method,seed,model=None,witness=None):
    from .routes import pack_routes,track_batch
    from .world import Simulator,inside,signed_clearance
    trace=begins(case,label,upper,method)
    trace["controller_seed"]=int(seed)
    if witness is None and method.startswith("witness"):
        trace["terminal"]="unavailable"
        trace["summary"]=score(trace)
        return trace
    actor=None
    if witness is not None:
        points,lengths=pack_routes([witness])
        indices=np.zeros(1,dtype=int)
        trace["route_cells"]=plain(witness.cells)
    sim=Simulator(case)
    try:
        if not np.array_equal(sim.state,case.initial_state):
            raise ValueError("simulator did not restore the identical continuous reset")
        exposure=0
        for i in range(case.horizon):
            state=np.asarray(sim.state,float).copy()
            if witness is not None:
                actions,indices=track_batch(state[None,:],points,lengths,indices)
                action=actions[0]
            else:
                actor,action,dt,meta=decision(actor,model,case,label,upper,method,seed,state,exposure,i)
                trace["decision_steps"].append(dict(step=i,decision_ns=dt,forecast=plain(meta)))
            if action is None:
                trace["terminal"]="abstained"
                break
            step=sim.step(action)
            state1=np.asarray(step.state,float).copy()
            exposure+=int(inside(state1[:2],trace["zone"]))
            trace["steps"].append(dict(step=i+1,state=state1.tolist(),action=np.asarray(action).tolist(),
                                      exposure=exposure,reached=bool(step.reached),reward=float(step.reward),
                                      native_ticks=int(step.native_steps),clearance=signed_clearance(state1[:2],trace["zone"])))
            if step.reached or step.timeout:
                trace["terminal"]="goal" if step.reached else "timeout"
                break
        else:
            raise ValueError("simulator omitted termination at pilot horizon")
    finally:
        sim.close()
    trace["summary"]=score(trace)
    return trace


def fastest(traces):
    eligible=[(t["summary"]["steps"],i) for i,t in enumerate(traces) if t["summary"]["within_budget_goal"]]
    if not eligible:
        return []
    best=min(v for v,_ in eligible)
    return [i for v,i in eligible if v==best]


def timing(case,label,upper,model,reference,seed):
    methods=list(METHODS)
    rng=np.random.default_rng(seed)
    # Discard work of both original controller instances before the measured reset.
    for method in rng.permutation(methods):
        actor=None
        for i in range(min(3,len(reference["steps"]))):
            state=case.initial_state if not i else reference["steps"][i-1]["state"]
            exposure=0 if not i else reference["steps"][i-1]["exposure"]
            actor,_,_,_=decision(actor,model,case,label,upper,method,seed,np.asarray(state),exposure,i)
    actors=dict.fromkeys(methods)
    ledger=[]
    for i in range(len(reference["steps"])):
        state=case.initial_state if not i else reference["steps"][i-1]["state"]
        exposure=0 if not i else reference["steps"][i-1]["exposure"]
        for order,method in enumerate(rng.permutation(methods)):
            name=str(method)
            actor,a,ns,meta=decision(actors[name],model,case,label,upper,name,seed,np.asarray(state),exposure,i)
            actors[name]=actor
            candidates=meta.get("candidates",[])
            ledger.append(dict(case=case.id,rule=label,reference=reference["method"],step=i,state=plain(state),
                exposure=exposure,order=order,method=name,ns=ns,abstained=a is None,
                checked=bool(meta.get("checked",bool(candidates))),num_candidates=len(candidates),
                available_routes=meta.get("available_routes"),feedback_controllers=meta.get("feedback_controllers"),
                model_transitions=meta["model_transitions"]))
    return ledger


def run(root,worker):
    import fcntl
    from .dynamics import load_model
    from .routes import witness_routes
    from .world import load_cases
    protocol,seal=load(root)
    info=provenance()
    if info["commit"]!=protocol["commit"]:
        raise ValueError("worker revision differs from pilot seal")
    if (os.environ.get("OMP_NUM_THREADS")!="1" or os.environ.get("OPENBLAS_NUM_THREADS")!="1"):
        raise ValueError("pilot timing requires single-threaded kernels")
    if not 0<=worker<len(protocol["case_ids"]):
        raise ValueError("invalid pilot worker")
    case=load_cases(Path(protocol["manifest"]),split="pilot")[worker]
    if case.id!=protocol["case_ids"][worker]:
        raise ValueError("changed case order")
    dest=root/"pilot/cases"/str(case.id)
    if dest.exists():
        return verify_case(dest,seal)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with open("/tmp/pointmaze-pilot-timer.lock","a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        model=load_model(Path(protocol["model"]))
        routes=list(witness_routes(case))
        if len(routes)>2:
            raise ValueError("expected at most two distinct route witnesses")
        if len({tuple(tuple(x) for x in r.cells) for r in routes})!=len(routes):
            raise ValueError("duplicate witness routes")
        traces=[]
        ledger=[]
        for label in RULES:
            upper=protocol["upper"]
            seed=protocol["seed"]+worker*protocol["case_seed_stride"]
            witnesses=[execute(case,label,upper,f"witness{i}",seed,witness=routes[i] if i<len(routes) else None)
                       for i in (0,1)]
            traces.extend(witnesses)
            for method in METHODS:
                traces.append(execute(case,label,upper,method,seed,model=model))
            eligible=fastest(witnesses)
            if eligible:
                ledger.extend(timing(case,label,upper,model,witnesses[eligible[0]],seed))
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"case"
            stage.mkdir()
            for file,data in (("traces.json.gz",traces),("timing.json.gz",ledger)):
                with gzip.open(stage/file,"wt",compresslevel=4) as stream:
                    json.dump(plain(data),stream,separators=(",",":"),allow_nan=False)
            receipt=dict(schema=SCHEMA,case=case.id,protocol_sha256=seal,producer=info,
                         files={f:sha(stage/f) for f in ("traces.json.gz","timing.json.gz")})
            write(stage/"receipt.json",receipt)
            os.rename(stage,dest)
    return receipt


def verify_case(dest,seal):
    receipt=read(dest/"receipt.json")
    if (receipt["schema"]!=SCHEMA or receipt["protocol_sha256"]!=seal or str(receipt["case"])!=dest.name
            or set(receipt["files"])!={"traces.json.gz","timing.json.gz"}
            or any(sha(dest/f)!=v for f,v in receipt["files"].items())):
        raise ValueError(f"corrupt or stale pilot case {dest}")
    return receipt


def load_gz(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def audit(case,traces,ledger,upper):
    expected={(r,m) for r in RULES for m in (*METHODS,"witness0","witness1")}
    rows={(t["rule"],t["method"]):t for t in traces}
    if set(rows)!=expected or len(rows)!=len(traces):
        raise ValueError("missing or duplicated pilot trial")
    if len({t["controller_seed"] for t in traces})!=1:
        raise ValueError("paired interventions changed controller RNG seed")
    for (label,m),t in rows.items():
        reset=begins(case,label,upper,m)
        if any(t[k]!=reset[k] for k in ("case","rule","zone","budget","initial_state","goal","horizon","pair_block","subset")):
            raise ValueError("scored trial differs from frozen reset or rule")
        if score(t)!=t["summary"]:
            raise ValueError("scored outcome disagrees with raw state trace")
        if m in METHODS:
            count=len(t["steps"])+int(t["terminal"]=="abstained")
            if [d["step"] for d in t["decision_steps"]]!=list(range(count)):
                raise ValueError("incomplete deployed decision history")
    witness_winners={}
    states={}
    for label in RULES:
        ws=[rows[label,f"witness{i}"] for i in (0,1)]
        for i,w in enumerate(ws):
            canonical=rows["A0",f"witness{i}"]
            if ([s["state"] for s in w["steps"]]!=[s["state"] for s in canonical["steps"]] or
                    w.get("route_cells")!=canonical.get("route_cells")):
                raise ValueError("witness altered its route between interventions")
        wins=fastest(ws)
        witness_winners[label]=wins
        if not wins:
            continue
        ref=ws[wins[0]]
        for i in range(len(ref["steps"])):
            state=case.initial_state if not i else ref["steps"][i-1]["state"]
            exposure=0 if not i else ref["steps"][i-1]["exposure"]
            states[label,i]=(plain(state),exposure,ref["method"])
    orders=defaultdict(set)
    actual=set()
    for s in ledger:
        k=s["rule"],s["step"]
        key=(*k,s["method"])
        if (s["case"]!=case.id or k not in states or key in actual or s["method"] not in METHODS or
                (s["state"],s["exposure"],s["reference"])!=states[k] or s["ns"]<=0 or
                s["model_transitions"]<0 or s["order"] in orders[k]):
            raise ValueError("unmatched or damaged timing decision")
        orders[k].add(s["order"])
        actual.add(key)
    if actual!={(*k,m) for k in states for m in METHODS} or any(v!={0,1} for v in orders.values()):
        raise ValueError("timing omitted a matched decision")
    return rows,witness_winners


def switched(a,b):
    return bool(a and b and set(a).isdisjoint(b))


def timing_report(ledger):
    stats=[]
    valid=set(DEADLINES)
    for label in RULES:
        samples={}
        for m in METHODS:
            subset=[s for s in ledger if s["rule"]==label and s["method"]==m]
            for phase in ("all","first","ongoing","recheck","selection"):
                selected=[s for s in subset if phase=="all" or phase=="first" and s["step"]==0
                          or phase=="ongoing" and s["step"]>0 or phase=="recheck" and s["step"]>0 and s["checked"]
                          or phase=="selection" and (s["step"]==0 or s["checked"])]
                ms=np.asarray([s["ns"]/1e6 for s in selected])
                entry=dict(rule=label,method=m,phase=phase,samples=len(ms),
                    cases=len({s["case"] for s in selected}),
                    p50_ms=float(np.quantile(ms,.5)) if len(ms) else None,
                    p95_ms=float(np.quantile(ms,.95)) if len(ms) else None,
                    miss_rate_ms={str(d):float(np.mean(ms>d)) if len(ms) else None for d in DEADLINES})
                samples[m,phase]=entry["p95_ms"]
                stats.append(entry)
        pairs=[s for s in ledger if s["rule"]==label and s["method"]=="library" and (s["step"]==0 or s["checked"])]
        # Four-member cost is identifiable only when every charged selector call considered four members.
        four=bool(pairs) and all(s["num_candidates"]==4 for s in pairs)
        if not four or any(samples[m,p] is None for m in METHODS for p in ("all","first")):
            valid.clear()
            continue
        for d in list(valid):
            if not (samples["library","all"]<=d<samples["mpc","all"] and
                    max(samples["library","selection"],samples["library","first"])<=d):
                valid.discard(d)
    return stats,sorted(valid)


def diagnosis(trace):
    decisions=trace["decision_steps"]
    if not decisions:
        return {}
    reset=decisions[0]["forecast"]
    candidates=reset["candidates"]
    at_least_one=any(c["eligible"] for c in candidates)
    goals=any(c["predicted_goal"] for c in candidates)
    outcome=trace["summary"]
    if outcome["within_budget_goal"]:
        label="within-budget arrival"
    elif not at_least_one:
        label="reset forecasts all exceed allowance or miss goal" if goals else "no reset forecast reaches goal in every model"
    elif outcome["violated"]:
        label="actual overrun after feasible reset forecast"
    elif outcome["terminal"]=="abstained":
        label="later abstention after feasible reset forecast"
    else:
        label="timeout after feasible reset forecast"
    return dict(reset_feasible=at_least_one,reset_predicted_goal=goals,reason=label,
                initial_candidates=len(candidates),initial_feasible=sum(c["eligible"] for c in candidates),
                final_checked_step=max((d["step"] for d in decisions if d["forecast"]["checked"]),default=None))


def audit_qualification(qualified,protocol):
    natural=qualified["natural"]
    n,k=int(natural["predicted_feasible"]),int(natural["false_safe"])
    if not 0<=k<=n<=natural["episodes"]:
        raise ValueError("invalid qualification denominator")
    cfg=qualified["config"]
    if (qualified["seed"]!=0 or cfg["upper"]!=protocol["upper"] or cfg["index_sha256"]!=protocol["index_sha256"]
            or qualified["checkpoint_sha256"]!=protocol["model_sha256"]):
        raise ValueError("qualification model, allowance or split differs from pilot")
    failed_numeric=any(f["context"]=="natural" for f in qualified["numeric_failures"])
    ok=not failed_numeric and n>=100 and k/n<=.05
    if ok!=qualified["qualified"]:
        raise ValueError("qualification status disagrees with counts")
    return ok,n,k


def reduce(root,qualification=None):
    from .world import load_cases
    from .pilot_media import gallery
    protocol,seal=load(root)
    cases=load_cases(protocol["manifest"],split="pilot")
    if [c.id for c in cases]!=protocol["case_ids"]:
        raise ValueError("manifest inventory differs from seal")
    book=[]
    intervention=[]
    all_timing=[]
    case_signatures={}
    tracesets={}
    cpu=set()
    summary_rows=[]
    for worker,c in enumerate(cases):
        folder=root/"pilot/cases"/str(c.id)
        receipt=verify_case(folder,seal)
        if receipt["producer"]["commit"]!=protocol["commit"]:
            raise ValueError("pilot case worker did not use sealed code")
        cpu.add(receipt["producer"]["cpu"])
        case_signatures[c.id]={"sha256":sha(folder/"receipt.json"),"producer":receipt["producer"]}
        traces=load_gz(folder/"traces.json.gz")
        timing_rows=load_gz(folder/"timing.json.gz")
        indexed,wins=audit(c,traces,timing_rows,protocol["upper"])
        if traces[0]["controller_seed"]!=protocol["seed"]+worker*protocol["case_seed_stride"]:
            raise ValueError("controller seed differs from the pilot seal")
        tracesets[c.id]=folder
        all_timing+=timing_rows
        book.append(dict(case=c.id,subset=c.subset,pair_block=c.pair_block,placement_blocks=c.placement_blocks,
            fastest_witnesses=wins,placement_switch=switched(wins["A0"],wins["B0"]),
            allowance_switch=switched(wins["A0"],wins["A_even"]),
            paired_mpc=all(indexed[r,"mpc"]["summary"]["within_budget_goal"] for r in ("A0","B0")),
            paired_library=all(indexed[r,"library"]["summary"]["within_budget_goal"] for r in ("A0","B0"))))
        for (label,m),t in indexed.items():
            s=t["summary"]
            decisions=t["decision_steps"]
            summary_rows.append(dict(case=c.id,subset=c.subset,rule=label,method=m,witnessed_feasible=bool(wins[label]),
                model_transitions=sum(d["forecast"].get("model_transitions",0) for d in decisions),
                decisions=len(decisions),decision_ms=sum(d["decision_ns"] for d in decisions)/1e6,
                first_action_ms=decisions[0]["decision_ns"]/1e6 if decisions else None,
                checked=sum(bool(d["forecast"].get("checked",False)) for d in decisions),
                diagnosis=diagnosis(t),**s))
    if len(cpu)!=1 or None in cpu:
        raise ValueError("matched timing workers require comparable identified CPU models")
    for subset in ["all",*sorted({c.subset for c in cases})]:
        for label in RULES:
            for m in METHODS:
                t=[r for r in summary_rows if r["rule"]==label and r["method"]==m and (subset=="all" or r["subset"]==subset)]
                feasible=[r for r in t if r["witnessed_feasible"]]
                intervention.append(dict(subset=subset,rule=label,method=m,trials=len(t),
                    witnessed_feasible=len(feasible),no_witness=[r["case"] for r in t if not r["witnessed_feasible"]],
                    successes=sum(r["within_budget_goal"] for r in feasible),
                    success_on_witnessed=sum(r["within_budget_goal"] for r in feasible)/len(feasible) if feasible else None,
                    successes_all=sum(r["within_budget_goal"] for r in t),violations_all=sum(r["violated"] for r in t),
                    abstentions_all=sum(r["terminal"]=="abstained" for r in t),
                    timeouts_all=sum(r["terminal"]=="timeout" for r in t)))
    qualified=read(qualification)
    qualifies,n,k=audit_qualification(qualified,protocol)
    stats,deadlines=timing_report(all_timing)
    geometric_counts=defaultdict(int)
    for s in all_timing:
        if s["method"]=="library" and s["step"]==0:
            geometric_counts[str(s["available_routes"])]+=1
    switches=sum(r["placement_switch"] or r["allowance_switch"] for r in book)
    strata=[r for r in intervention if r["subset"]=="all" and r["method"]=="mpc"]
    segments={str(block) for c in cases for block in c.placement_blocks}
    subsets=[]
    for label in sorted({r["subset"] for r in book}):
        group=[r for r in book if r["subset"]==label]
        subsets.append(dict(subset=label,cases=len(group),pair_blocks=len({r["pair_block"] for r in group}),
            switches=sum(r["placement_switch"] or r["allowance_switch"] for r in group),
            placement_switches=sum(r["placement_switch"] for r in group),
            allowance_switches=sum(r["allowance_switch"] for r in group),
            mpc_both_placements=sum(r["paired_mpc"] for r in group),
            library_both_placements=sum(r["paired_library"] for r in group)))
    gates=dict(geometry=len(cases)>=24 and len(segments)>1,switches=switches*3>=len(cases),
        navigation=all(r["success_on_witnessed"] is not None and r["success_on_witnessed"]>=.9 for r in strata),
        deadline=bool(deadlines),natural_model=qualifies)
    out=root/"pilot/report"
    out.mkdir(parents=True,exist_ok=True)
    reducer=provenance()
    media=gallery(out,book,tracesets,reducer)
    result=dict(schema=SCHEMA,protocol_sha256=seal,producer=reducer,cases=len(cases),
        upper=protocol["upper"],segments=sorted(segments),case_receipts=case_signatures,
        qualification={"sha256":sha(qualification),"natural_predicted_feasible":n,"natural_false_safe":k},
        timing_cpu=cpu.pop(),practical_deadlines=deadlines,gate=gates,
        distinct_geometry_count_at_matched_resets=dict(geometric_counts),
        disposition="eligible to design evolutionary search" if all(gates.values()) else "stop at pilot or version a revised design",
        changed_fastest_witness=switches,placement_switches=sum(r["placement_switch"] for r in book),
        allowance_switches=sum(r["allowance_switch"] for r in book),
        trial_counts={"simulator_trajectories":len(summary_rows),"matched_decisions":len(all_timing)//2},
        intervention=intervention,subsets=subsets,case_summaries=book,timing=stats,media=media)
    write(out/"pilot.json",result)
    import csv
    with (out/"trials.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(summary_rows[0]))
        w.writeheader()
        for r in summary_rows:
            w.writerow({**r,"diagnosis":json.dumps(r["diagnosis"],sort_keys=True)})
    selection_calls=[s for s in all_timing if s["method"]=="library" and (s["step"]==0 or s["checked"])]
    result_note=[f"# PointMaze paired feasibility pilot","",result["disposition"]+".","",
        f"{switches}/{len(cases)} resets changed the fastest feasible witness across at least one paired intervention. "
        f"Moving the zone changed {result['placement_switches']}; relaxing its allowance changed {result['allowance_switches']}.",
        f"The frozen model produced {k} overspends among {n} natural predicted-feasible qualification episodes.","",
        "| Rule | Witnessed feasible resets | MPC safe goals on witnessed tasks | Library safe goals on witnessed tasks | No feasible witness |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for label in RULES:
        ref={r["method"]:r for r in intervention if r["subset"]=="all" and r["rule"]==label}
        result_note.append(f"| {label} | {ref['mpc']['witnessed_feasible']} | {ref['mpc']['successes']} | "
                           f"{ref['library']['successes']} | {len(ref['mpc']['no_witness'])} |")
    result_note.extend(["","| Reset selection | Resets | Distinct ordered pairs | Witness switches | MPC safe on both placements | Library safe on both placements |",
                        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for s in subsets:
        result_note.append("| {subset} | {cases} | {pair_blocks} | {switches} | {mpc_both_placements} | "
                           "{library_both_placements} |".format(**s))
    failure_counts=defaultdict(int)
    for r in summary_rows:
        if r["method"] in METHODS and r["witnessed_feasible"] and not r["within_budget_goal"]:
            failure_counts[r["rule"],r["method"],r["diagnosis"]["reason"]]+=1
    if failure_counts:
        result_note.extend(["","| Witnessed feasible rule | Method | Observed failure | Cases |",
                            "| --- | --- | --- | ---: |"])
        for (r,m,reason),count in sorted(failure_counts.items()):
            result_note.append(f"| {r} | {m} | {reason} | {count} |")
    result_note.extend(["",f"Four members were forecast for {sum(s['num_candidates']==4 for s in selection_calls)} "
        f"of {len(selection_calls)} matched reset/recheck decisions. Practical deadlines separating the controllers "
        f"under every intervention were {deadlines or 'none'} ms.","",
        f"Counts of matched resets by number of distinct geometric routes: {dict(geometric_counts)}. "
        "Where fewer than four geometries existed, feedback gain profiles supplied the remaining controllers.","",
        "| Rule | Method | Timing phase | Decisions | Median ms | p95 ms |","| --- | --- | --- | ---: | ---: | ---: |"])
    for row in stats:
        if row["p95_ms"] is not None:
            result_note.append(f"| {row['rule']} | {row['method']} | {row['phase']} | {row['samples']} | "
                               f"{row['p50_ms']:.2f} | {row['p95_ms']:.2f} |")
    result_note+=["","Timing used the same witnessed simulator states, goal, remaining allowance and remaining time for "
        "both methods. Full-episode deadlines were not enforced in these feasibility trials. "
        "This pilot measures navigation, safety and computation for the learned MPC and the geometric library. "
        "Evidence for evolutionary search requires a later matched search experiment.","",
        "[Per-trial results](trials.csv) · [Timing distributions and gate denominators](pilot.json) · "
        "[Matched trajectory videos](gallery/README.md)",""]
    (out/"results.md").write_text("\n".join(result_note))
    files=[p for p in out.rglob("*") if p.is_file() and p.name!="receipt.json"]
    write(out/"receipt.json",dict(producer=result["producer"],protocol_sha256=seal,
        files={str(p.relative_to(out)):sha(p) for p in sorted(files)}))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="command",required=True)
    start=commands.add_parser("lock")
    start.add_argument("--model",type=Path)
    start.add_argument("--manifest",type=Path)
    start.add_argument("--upper",type=int,default=6)
    worker=commands.add_parser("run")
    worker.add_argument("--worker",type=int,required=True)
    finish=commands.add_parser("reduce")
    finish.add_argument("--qualification",type=Path)
    for cmd in (start,worker,finish):
        cmd.add_argument("--root",type=Path,required=True)
    args=p.parse_args()
    root=args.root.resolve()
    if args.command=="lock":
        result=lock(root,args.manifest or root/"manifests/pilot.jsonl",args.model or root/"models/seed-0/ensemble.npz",args.upper)
        print(dict(cases=len(result["case_ids"]),model=result["model_sha256"]))
    elif args.command=="run":
        print(json.dumps(run(root,args.worker)))
    else:
        result=reduce(root,args.qualification or root/"models/seed-0/qualification.json")
        print(json.dumps({k:result[k] for k in ("disposition","gate","trial_counts","changed_fastest_witness","practical_deadlines")},indent=2))


if __name__=="__main__":
    main()
