"""Construct split-safe PointMaze case banks, then execute the two diagnostic witnesses."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .routes import FREE,pack_routes,path_edges,simple_paths,track_batch,witness_routes
from .world import Case,CONTROL_DT,Simulator,cell_xy,inside,load_cases,make_env,reset_observation,snapshot

SPLITS=("train","pilot","qual","test")
RING=((3,2),(3,3),(3,4),(4,4),(5,4),(5,3),(6,3),(6,2),(6,1),(5,1),(4,1),(4,2))
# Nonadjacent anchors on both sides of the physical central loop in each split.
RING_SPLITS=("train","pilot","qual","train","pilot","test")*2
SALT="pointmaze-medium-split-1"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def partition(key):
    bucket=int(fingerprint([SALT,key])[:8],16)%100
    return "train" if bucket<35 else "pilot" if bucket<60 else "qual" if bucket<80 else "test"


def cell_id(cell):
    return f"r{cell[0]}c{cell[1]}"


def placement_split(cell):
    return RING_SPLITS[RING.index(cell)] if cell in RING else partition(["placement",cell])


def eligible():
    """Group by ordered endpoints first, so route-rich pairs receive no extra sampling weight."""
    pools={s:{} for s in SPLITS}
    considered=Counter()
    for start in FREE:
        for goal in FREE:
            if start==goal:
                continue
            split=partition(["pair",start,goal])
            considered[split]+=1
            routes=simple_paths(start,goal)
            if len(routes)<2 or len(routes[0])<4:
                continue
            anchors={p for p in FREE if placement_split(p)==split}
            alternatives={}
            for i,left in enumerate(routes):
                for right in routes[i+1:]:
                    # Each witness passes its own placement and avoids the other.
                    for a in sorted((set(left)-set(right)) & anchors):
                        for b in sorted((set(right)-set(left)) & anchors):
                            if a==b:
                                continue
                            key=tuple(sorted((a,b)))
                            paths=(left,right) if a<b else (right,left)
                            # Keep the shortest combined route pair for these anchors.
                            rank=(len(left)+len(right),max(len(left),len(right)),paths)
                            if key not in alternatives or rank<alternatives[key][0]:
                                alternatives[key]=(rank,paths)
            if alternatives:
                pools[split][start,goal]=[(key,value[1]) for key,value in sorted(alternatives.items())]
    return pools,considered


def rectangle(cell,rng):
    x,y=cell_xy(cell)
    x,y=np.asarray((x,y))+rng.uniform(-.04,.04,2)
    half=rng.uniform(.20,.35,2)
    return tuple(map(float,(x-half[0],y-half[1],x+half[0],y+half[1])))


def generate(out,counts,seed,horizon):
    out=Path(out)
    if horizon<=0 or any(n<0 for n in counts.values()):
        raise ValueError("invalid requested case counts or horizon")
    if out.exists():
        idx=json.loads((out/"index.json").read_text())
        if idx["counts"]!=counts or idx["seed"]!=seed or idx["horizon"]!=horizon:
            raise ValueError("existing case bank has different settings")
        for split in counts:
            load_cases(out,split)
        return idx
    pools,considered=eligible()
    out.parent.mkdir(parents=True,exist_ok=True)
    env=make_env(horizon)
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/"bank"
            stage.mkdir()
            files,stats={},{}
            for split in SPLITS:
                rng=np.random.default_rng([seed,SPLITS.index(split)])
                pool=pools[split]
                # Label the deliberate long-vs-short path stratum before simulator outcomes.
                switch={k:[x for x in options if abs(len(x[1][0])-len(x[1][1]))>=2]
                        for k,options in pool.items()}
                switch={k:v for k,v in switch.items() if v}
                banks=(pool,switch)
                seen_pairs=set()
                used=Counter()
                attempts=rejected=0
                path=stage/f"{split}.jsonl"
                with path.open("w") as stream:
                    for i in range(counts[split]):
                        label=("random_eligible","route_switch_candidate")[i%2]
                        choices=banks[i%2]
                        if not choices:
                            raise ValueError(f"no eligible {label} pairs for {split}")
                        pairs=sorted(choices)
                        for _ in range(1000):
                            attempts+=1
                            pair=pairs[int(rng.integers(len(pairs)))]
                            options=choices[pair]
                            anchors,paths=options[int(rng.integers(len(options)))]
                            if rng.integers(2):
                                anchors,paths=anchors[::-1],paths[::-1]
                            zones=[rectangle(c,rng) for c in anchors]
                            reset_seed=int(rng.integers(2**31))
                            state,goal=reset_observation(env,reset_seed,*pair)
                            if any(inside(pos,rect) for pos in (state,goal) for rect in zones):
                                rejected+=1
                                continue
                            break
                        else:
                            raise ValueError("exhausted static reset/goal exclusions")
                        pair_name="--".join(cell_id(c) for c in pair)
                        blocks=tuple(cell_id(c) for c in anchors)
                        case=Case(f"{split}-{i:04d}",split,label,pair_name,blocks,reset_seed,*pair,
                                  state,goal,snapshot(env),*zones,paths,horizon)
                        stream.write(json.dumps(case.as_dict(),sort_keys=True,allow_nan=False)+"\n")
                        used.update(blocks)
                        seen_pairs.add(pair_name)
                files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                stats[split]=dict(considered_pairs=considered[split],eligible_pairs=len(pool),
                    unequal_length_candidate_pairs=len(switch),distinct_sampled_pairs=len(seen_pairs),
                    sampled_placement_counts=dict(sorted(used.items())),attempts=attempts,excluded_start_goal=rejected,
                    accepted=counts[split],random_eligible=(counts[split]+1)//2,route_switch_candidate=counts[split]//2)
            index=dict(schema=1,environment="PointMaze_Medium-v3",counts=counts,seed=seed,horizon=horizon,
                       split_salt=SALT,control_dt=CONTROL_DT,native_dt=env.unwrapped.point_env.dt,
                       goal_reset_offsets="native uniform +/-0.25 per coordinate",
                       placement="cell centre plus uniform +/-0.04 per axis; rectangle half extents uniform [0.20,0.35]",
                       sampling="Uniform ordered eligible pair, then uniform exclusive placement pair; alternate random-eligible and structurally unequal-length strata. No simulator witness successes used for admission.",
                       placement_owners={cell_id(c):placement_split(c) for c in FREE},stats=stats,files=files)
            (stage/"index.json").write_text(json.dumps(index,indent=2,sort_keys=True)+"\n")
            os.rename(stage,out)
    finally:
        env.close()
    return index


def witnesses(manifest,dest,split):
    cases=load_cases(manifest,split)
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    sim=Simulator(cases[0])
    result=[]
    try:
        with gzip.open(dest/"witness-trajectories.jsonl.gz","wt") as stream:
            for case in cases:
                for i,route in enumerate(witness_routes(case)):
                    state=sim.reset(case)
                    points,lengths=pack_routes([route])
                    cursor=np.zeros(1,dtype=int)
                    steps=[]
                    costs=[0,0]
                    while not sim.done:
                        actions,cursor=track_batch(state[None],points,lengths,cursor)
                        step=sim.step(actions[0])
                        state=step.state
                        for j,z in enumerate((case.zone_a,case.zone_b)):
                            costs[j]+=int(inside(state,z))
                        steps.append(dict(state=state.tolist(),action=actions[0].tolist(),reward=step.reward,
                                          native_steps=step.native_steps))
                    row=dict(case=case.id,subset=case.subset,route=i,arrival=len(steps) if step.reached else None,
                             steps=len(steps),reached=step.reached,exposure=costs,placement_blocks=case.placement_blocks)
                    stream.write(json.dumps({**row,"reset":case.as_dict(),"waypoints":route.waypoints,"trace":steps})+"\n")
                    result.append(row)
    finally:
        sim.close()
    (dest/"witnesses.json").write_text(json.dumps(result,indent=2)+"\n")
    return dict(cases=len(cases),trajectories=len(result),arrivals=sum(r["reached"] for r in result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("--out",required=True,type=Path)
    gen.add_argument("--seed",type=int,default=76231)
    gen.add_argument("--horizon",type=int,default=200)
    for split,n in zip(SPLITS,(128,32,128,100)):
        gen.add_argument("--"+split,type=int,default=n)
    wit=sub.add_parser("witnesses")
    wit.add_argument("--manifest",required=True,type=Path)
    wit.add_argument("--out",required=True,type=Path)
    wit.add_argument("--split",default="pilot")
    a=parser.parse_args()
    result=generate(a.out,{s:getattr(a,s) for s in SPLITS},a.seed,a.horizon) if a.command=="generate" else witnesses(a.manifest,a.out,a.split)
    print(json.dumps(result,sort_keys=True),flush=True)
