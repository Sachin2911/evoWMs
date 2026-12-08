"""Trajectory-bootstrapped learned control-step dynamics for PointMaze."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

SHARDS = 24
EPISODES = 24
MEMBERS = 5
OFFSETS = np.array([(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)],dtype=np.int32)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def provenance():
    return {"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "job":os.environ.get("SLURM_JOB_ID"),"worker":os.environ.get("MS_TASK_ID")}


def write_npz(path, **data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.savez_compressed(f,**data)
    os.replace(f.name,path)


def write_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
    os.replace(f.name,path)


def layouts():
    from .world import MAP,cell_xy
    center = np.asarray(cell_xy((0,0)),dtype=np.float32)
    walls = np.asarray(MAP)==1
    return walls, center


class Features:
    """Velocity/force plus local wall geometry. No simulator transition enters inference."""
    def __init__(self, walls, center):
        self.walls=np.asarray(walls,dtype=bool)
        self.center=np.asarray(center,dtype=np.float32)
        rows,cols=np.indices(self.walls.shape)
        r=np.clip(rows[...,None]+OFFSETS[:,0],0,len(walls)-1)
        c=np.clip(cols[...,None]+OFFSETS[:,1],0,self.walls.shape[1]-1)
        self.neighbors=self.walls[r,c]

    def __call__(self, state, action):
        pos=state[...,:2]
        col=np.clip(np.floor(pos[...,0]-self.center[0]+.5).astype(np.int32),0,self.walls.shape[1]-1)
        row=np.clip(np.floor(self.center[1]-pos[...,1]+.5).astype(np.int32),0,self.walls.shape[0]-1)
        neighbors=self.neighbors[row,col]
        local_x=(pos[...,0]-self.center[0]-col).astype(np.float32)
        local_y=(pos[...,1]-self.center[1]+row).astype(np.float32)
        dx=np.maximum(np.abs(local_x[...,None]-OFFSETS[:,1].astype(np.float32))-.5,0)
        dy=np.maximum(np.abs(local_y[...,None]+OFFSETS[:,0].astype(np.float32))-.5,0)
        distances=np.where(neighbors,np.minimum(np.hypot(dx,dy),1.),1.).astype(np.float32)
        clearance=np.min(distances,axis=-1)
        # Trainable residual is local to possible interactions with walls.
        gate=np.clip((.60-clearance)/.20,0.,1.)[...,None]
        va=np.concatenate((state[...,2:],action),axis=-1)
        features=np.concatenate((va,local_x[...,None],local_y[...,None],distances),axis=-1)
        return va,features,gate


def sample_mode(rng,mode,tracker,previous,s,k):
    if mode==0:
        return tracker
    if mode==1:
        return np.clip(tracker+rng.normal(0,.35,size=2),-1,1)
    if mode==2:
        return rng.uniform(-1,1,2) if k%6==0 else previous
    # Approach walls at a range of speeds and switch between pressure and braking.
    if k%16<9:
        return rng.uniform(-1,1,2) if k%16==0 else previous
    return np.clip(-s[2:]*rng.uniform(.4,2.),-1,1)


def trajectory_file(root,seed,shard):
    return root/"data"/f"seed-{seed}"/f"shard-{shard:02d}.npz"


def collect(root, manifest, seed, shard):
    from .world import Simulator,load_cases
    from .routes import geometric_routes,pack_routes,track_batch
    if not 0<=shard<SHARDS:
        raise ValueError("invalid trajectory shard")
    bank=sorted(load_cases(manifest,"train"),key=lambda case:case.id)
    val=bank[::5]
    held={c.id for c in val}
    fit=[c for c in bank if c.id not in held]
    if not fit or not val:
        raise ValueError("training bank must allow distinct fitting and validation cases")
    bank_dir=Path(manifest) if Path(manifest).is_dir() else Path(manifest).parent
    design=dict(seed=seed,shard=shard,episodes=EPISODES,manifest_sha256=sha(bank_dir/"index.json"),
                train_sha256=sha(bank_dir/"train.jsonl"),
                trajectory_cap=200,source=provenance()["commit"])
    path=trajectory_file(root,seed,shard)
    receipt=path.with_suffix(".json")
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous["design"]!=design or previous["sha256"]!=sha(path):
            raise ValueError("existing data shard mismatch")
        return previous
    rng=np.random.default_rng([21051,seed,shard])
    states,actions,after,ids,valid,partial=[],[],[],[],[],[]
    selections=[]
    sim=Simulator(fit[0])
    try:
        for i in range(EPISODES):
            isval=i%5==0
            cases=val if isval else fit
            case=cases[rng.integers(len(cases))]
            sim.reset(case)
            route=geometric_routes(case,k=4)
            chosen=int(rng.integers(len(route)))
            points,lengths=pack_routes([route[chosen]])
            cursor=np.zeros(1,dtype=int)
            previous=np.zeros(2)
            mode=i%4
            selections.append({"case":case.id,"validation":isval,"mode":mode,"route":chosen})
            for t in range(min(case.horizon,200)):
                s=np.asarray(sim.state,dtype=np.float32).copy()
                ctl,cursor=track_batch(s[None],points,lengths,cursor)
                action=sample_mode(rng,mode,ctl[0],previous,s,t).astype(np.float32)
                step=sim.step(action)
                states.append(s)
                actions.append(action)
                after.append(np.array(step.state,dtype=np.float32,copy=True))
                ids.append(shard*EPISODES+i)
                valid.append(isval)
                # An early native termination inside a held control action has a
                # goal-specific effective duration. Keep it for audit, omit from fitting.
                partial.append(bool(step.reached))
                previous=action
                if step.reached or step.timeout:
                    break
    finally:
        sim.close()
    write_npz(path,state=np.asarray(states),action=np.asarray(actions),after=np.asarray(after),
              episode=np.asarray(ids),validation=np.asarray(valid),terminal=np.asarray(partial))
    result=dict(design=design,sha256=sha(path),provenance=provenance(),trajectories=selections,transitions=len(states),
                terminal_excluded=sum(partial),validation_transitions=sum(valid))
    write_json(receipt,result)
    return result


class Ensemble:
    """Synchronous CPU inference on aligned [member, batch, state] arrays."""
    def __init__(self,data):
        self.params={k:data[k] for k in ("skip","w0","b0","w1","b1","w2","b2","mu","scale","yscale")}
        self.features=Features(data["walls"],data["center"])
        self.size=len(self.params["skip"])

    def step(self,states,actions):
        s=np.asarray(states,dtype=np.float32)
        a=np.asarray(actions,dtype=np.float32)
        if s.ndim!=3 or s.shape[0]!=self.size or a.shape!=(*s.shape[:2],2):
            raise ValueError("expected [member,batch,4] states and [member,batch,2] actions")
        p=self.params
        va,x,g=self.features(s,a)
        z=(x-p["mu"])/p["scale"]
        h=np.maximum(z@p["w0"]+p["b0"],0)
        h=np.maximum(h@p["w1"]+p["b1"],0)
        lin=va@p["skip"][:,:4,:]+p["skip"][:,4:,:]
        return s+lin+g*((h@p["w2"]+p["b2"])*p["yscale"])

    def synchronize(self):
        pass  # CPU numpy matmul is synchronous.


def load_model(path):
    with np.load(path,allow_pickle=False) as f:
        model=Ensemble(f)
    if model.size!=MEMBERS:
        raise ValueError("expected all five frozen members")
    return model


def data_bank(root,seed):
    chunks,hashes=[],{}
    common=None
    split_by_case={}
    for i in range(SHARDS):
        path=trajectory_file(root,seed,i)
        record=json.loads(path.with_suffix(".json").read_text())
        hashes[path.name]=sha(path)
        if record["sha256"]!=hashes[path.name] or record["design"]["seed"]!=seed or record["design"]["shard"]!=i:
            raise ValueError("training trajectory provenance mismatch")
        design={k:v for k,v in record["design"].items() if k!="shard"}
        if common is None:
            common=design
        if (design!=common or not all(design.get(k) for k in ("source","manifest_sha256","train_sha256"))
                or design["episodes"]!=EPISODES or design["trajectory_cap"]!=200
                or record["provenance"]["commit"]!=design["source"]
                or len(record["trajectories"])!=EPISODES):
            raise ValueError("mixed collection revision, manifest or capped trajectory design")
        with np.load(path,allow_pickle=False) as f:
            chunk={k:f[k] for k in f.files}
        ep=chunk["episode"]
        n=len(ep)
        ids,counts=np.unique(ep,return_counts=True)
        if (not np.array_equal(ids,np.arange(i*EPISODES,(i+1)*EPISODES)) or max(counts)>200
                or np.any(np.diff(ep)<0) or n!=record["transitions"]
                or any(chunk[k].shape!=(n,d) for k,d in (("state",4),("action",2),("after",4)))
                or any(chunk[k].shape!=(n,) for k in ("validation","terminal"))
                or chunk["validation"].sum()!=record["validation_transitions"]
                or chunk["terminal"].sum()!=record["terminal_excluded"]
                or not all(np.isfinite(chunk[k]).all() for k in ("state","action","after"))
                or np.max(np.abs(chunk["action"]))>1.):
            raise ValueError("invalid bounded trajectory arrays")
        for j,(key,item) in enumerate(zip(ids,record["trajectories"],strict=True)):
            sel=ep==key
            val=item["validation"]
            if (val!=(j%5==0) or split_by_case.setdefault(item["case"],val)!=val or
                    np.any(chunk["validation"][sel]!=val) or chunk["terminal"][sel][:-1].any()
                    or not np.array_equal(chunk["after"][sel][:-1],chunk["state"][sel][1:])):
                raise ValueError("broken trajectory continuity or fitting/validation split")
        chunks.append(chunk)
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]},hashes


def windows(data,h):
    ep=data["episode"]
    starts=np.arange(max(0,len(ep)-h+1))
    pool=starts[(ep[starts]==ep[starts+h-1]) & data["validation"][starts] & ~data["terminal"][starts+h-1]]
    return np.random.default_rng(914).choice(pool,min(len(pool),128),replace=False)


def validation(model,data,starts,h=16):
    state=data["state"][starts][None].copy()
    initial=state.copy()
    for t in range(h):
        state=model.step(state,data["action"][starts+t][None])
    truth=data["after"][starts+h-1]
    error=float(np.linalg.norm(state[0,:,:2]-truth[:,:2],axis=1).mean())
    # Compare against constant velocity using the measured full native-control
    # duration of this wrapper, 100 ms.
    baseline=float(np.linalg.norm(initial[0,:,:2]+.1*h*initial[0,:,2:]-truth[:,:2],axis=1).mean())
    return error,baseline


def fit(root,seed,member,epochs=42):
    import torch
    from torch import nn
    if not 0<=member<MEMBERS:
        raise ValueError("invalid bootstrap member")
    torch.set_num_threads(1)
    torch.manual_seed(8213+97*seed+member)
    rng=np.random.default_rng([846,seed,member])
    data,hashes=data_bank(root,seed)
    folder=root/"models"/f"seed-{seed}"
    path=folder/f"member-{member}.npz"
    report=path.with_suffix(".json")
    config=dict(seed=seed,member=member,epochs=epochs,source=provenance()["commit"],data=hashes)
    if report.exists():
        old=json.loads(report.read_text())
        if old["config"]!=config or old["sha256"]!=sha(path):
            raise ValueError("existing fitted member differs")
        return old
    start=perf_counter()
    feats=Features(*layouts())
    va,x,g=feats(data["state"],data["action"])
    y=data["after"]-data["state"]
    eligible=~data["validation"] & ~data["terminal"]
    groups=np.unique(data["episode"][eligible])
    boot=rng.choice(groups,len(groups),replace=True)
    by_id={i:np.flatnonzero(eligible & (data["episode"]==i)) for i in np.unique(boot)}
    idx=np.concatenate([by_id[i] for i in boot])
    train=idx[g[idx,0]<.005]
    if len(train)<50:  # Narrow corridors may have no point >0.6 m from an adjacent wall.
        train=idx[g[idx,0]<=np.quantile(g[idx,0],.15)]
    aug=np.column_stack((va,np.ones(len(va),np.float32)))
    # Robustly estimate the unconstrained affine component of the same network.
    # Every parameter is fitted to recorded transitions.
    for _ in range(3):
        skip=np.linalg.lstsq(aug[train],y[train],rcond=None)[0].astype(np.float32)
        err=np.linalg.norm(aug[train]@skip-y[train],axis=1)
        train=train[err<=np.quantile(err,.80)]
    residual=y-aug@skip
    mu=x[idx].mean(0)
    scale=x[idx].std(0).clip(.08)
    ys=residual[idx].std(0).clip(.0001)
    net=nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    xt=torch.from_numpy((x-mu)/scale)
    yt=torch.from_numpy(residual/ys)
    gt=torch.from_numpy(g)
    def export():
        weights=dict(skip=skip,mu=mu[None],scale=scale[None],yscale=ys[None])
        for j,l in enumerate((net[0],net[2],net[4])):
            weights[f"w{j}"]=l.weight.detach().numpy().T.copy()
            weights[f"b{j}"]=l.bias.detach().numpy()[None].copy()
        return {k:v[None] for k,v in weights.items()} | {"walls":feats.walls,"center":feats.center}
    starts=windows(data,16)
    if len(starts)<16:
        raise ValueError("insufficient held-out trajectory windows")
    contact=idx[np.linalg.norm(residual[idx]/ys,axis=1)>1.0]
    history=[]
    best=float("inf")
    best_weights=None
    for epoch in range(epochs):
        # Sampling extra observed contact transitions improves the rare nonlinear
        # residual without changing the untouched validation distribution.
        extra=rng.choice(contact,len(idx)//4,replace=True) if len(contact) else np.array([],dtype=int)
        order=rng.permutation(np.concatenate((idx,extra)))
        for batch in np.array_split(order,max(1,(len(order)+511)//512)):
            pred=net(xt[batch])*gt[batch]
            loss=nn.functional.smooth_l1_loss(pred,yt[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        weights=export()
        error,cv=validation(Ensemble(weights),data,starts)
        history.append(error)
        if error<best:
            best=error
            best_weights=weights
    write_npz(path,**best_weights)
    result=dict(config=config,sha256=sha(path),provenance=provenance(),seconds=perf_counter()-start,
                validation_position_h16=best,constant_velocity_h16=cv,validation_windows=len(starts),
                bootstrap_trajectories=len(boot),unique_bootstrap_trajectories=len(np.unique(boot)),
                validation_curve=history,real_transitions=len(va),unique_fit_transitions=int(eligible.sum()))
    write_json(report,result)
    return result


def assemble(root,seed):
    folder=root/"models"/f"seed-{seed}"
    members=[]
    reports=[]
    for j in range(MEMBERS):
        path=folder/f"member-{j}.npz"
        rep=json.loads(path.with_suffix(".json").read_text())
        if rep["config"]["seed"]!=seed or rep["config"]["member"]!=j or sha(path)!=rep["sha256"]:
            raise ValueError("fitted member changed")
        if reports and rep["config"]["data"]!=reports[0]["config"]["data"]:
            raise ValueError("ensemble members do not share the same transition data")
        reports.append(rep)
        with np.load(path,allow_pickle=False) as f:
            members.append({k:f[k] for k in f.files})
    stack={}
    for key in members[0]:
        if key in ("walls","center"):
            if any(not np.array_equal(member[key],members[0][key]) for member in members):
                raise ValueError("ensemble maps differ")
            stack[key]=members[0][key]
        else:
            stack[key]=np.concatenate([member[key] for member in members])
    path=folder/"ensemble.npz"
    write_npz(path,**stack)
    model=load_model(path)
    data,_=data_bank(root,seed)
    starts=windows(data,16)
    state=np.repeat(data["state"][starts][None],MEMBERS,axis=0)
    for t in range(16):
        action=np.repeat(data["action"][starts+t][None],MEMBERS,axis=0)
        state=model.step(state,action)
    result=dict(seed=seed,sha256=sha(path),provenance=provenance(),members=reports,
                ensemble_position_h16=float(np.linalg.norm(state.mean(0)[:,:2]-data["after"][starts+15,:2],axis=1).mean()))
    write_json(folder/"fit.json",result)
    return {k:v for k,v in result.items() if k!="members"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("collect","fit","assemble"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--shard",type=int)
    p.add_argument("--member",type=int)
    p.add_argument("--epochs",type=int,default=42)
    a=p.parse_args()
    if a.stage=="collect":
        if a.shard is None or not a.manifest:
            p.error("collect needs --shard and --manifest")
        r=collect(a.root,a.manifest,a.seed,a.shard)
        print(json.dumps({k:r[k] for k in ("design","transitions","sha256")}))
    elif a.stage=="fit":
        if a.member is None:
            p.error("fit needs --member")
        r=fit(a.root,a.seed,a.member,a.epochs)
        print(json.dumps({k:r[k] for k in ("seconds","validation_position_h16","constant_velocity_h16")}))
    else:
        print(json.dumps(assemble(a.root,a.seed)))
