"""Learned ensemble forecasts for the geometric library and warm-started constrained MPC."""
from dataclasses import dataclass

import numpy as np

from .routes import BRAKE, LOOKAHEAD, SPEED, pack_routes, route_library, track_batch
from .world import GOAL_RADIUS


@dataclass
class Forecast:
    arrival: np.ndarray
    exposure: np.ndarray
    paths: np.ndarray
    model_transitions: int

    def rank(self,budget):
        reached=self.arrival>0
        eligible=reached.all(axis=0) & (self.exposure.max(axis=0)<=budget)
        # For feasible plans, worst-member arrival first, then mean arrival and mean exposure.
        # All infeasible plans retain their ordering for the optimizer's intermediate fit.
        horizon=len(self.paths)-1
        times=np.where(reached,self.arrival,horizon+1)
        return sorted(range(times.shape[1]),key=lambda i:(not bool(eligible[i]),
                      int(np.maximum(self.exposure[:,i]-budget,0).max()),int((~reached[:,i]).sum()),
                      int(times[:,i].max()),float(times[:,i].mean()),float(self.exposure[:,i].mean()),i)),eligible


def forecast(model,state,points,lengths,indices,params,noise,goal,zone,horizon):
    """Propagate every policy through every learned model using its own feedback and stop mask."""
    ensemble=model.size
    n=len(points)
    states=np.broadcast_to(np.asarray(state,dtype=np.float32),(ensemble,n,4)).copy()
    points=np.tile(points,(ensemble,1,1))
    lengths=np.tile(lengths,ensemble)
    cursor=np.tile(indices,ensemble)
    gains=np.tile(params,(ensemble,1)).T
    horizon=max(0,int(horizon))
    exposure=np.zeros((ensemble,n),dtype=np.int32)
    arrival=np.zeros_like(exposure)
    paths=[states[:,:,:2].copy()]
    for t in range(horizon):
        ac,cursor=track_batch(states.reshape(-1,4),points,lengths,cursor,*gains)
        ac=ac.reshape(ensemble,n,2)
        if t<len(noise[0]):
            ac=np.clip(ac+noise[None,:,t],-1,1)
        nxt=model.step(states,ac)
        live=arrival==0
        states=np.where(live[:,:,None],nxt,states)
        x,y=states[:,:,0],states[:,:,1]
        exposure+=live & (zone[0]<=x) & (x<=zone[2]) & (zone[1]<=y) & (y<=zone[3])
        hit=live & (np.square(states[:,:,:2]-goal).sum(axis=-1)<=GOAL_RADIUS**2)
        arrival[hit]=t+1
        paths.append(states[:,:,:2].copy())
        if np.all(arrival>0):
            break
    # Count physically evaluated rows, including padded members after their predicted goal.
    return Forecast(arrival,exposure,np.asarray(paths),ensemble*n*(len(paths)-1))


def detail(result,i,route,eligible):
    xy=np.median(result.paths[:,:,i],axis=1)
    return {"route":int(route),"eligible":bool(eligible[i]),"predicted_goal":bool(np.all(result.arrival[:,i]>0)),
            "arrival":int(result.arrival[:,i].max()),"exposure":int(result.exposure[:,i].max()),
            "ensemble_exposures":result.exposure[:,i].tolist(),"ensemble_arrivals":result.arrival[:,i].tolist(),
            "predicted_xy":xy.tolist()}


class Controller:
    """Synchronous decision including path creation, forecasting, optimization and tracking.

    MPC searches three consecutive three-action residual blocks around feedback route seeds.
    The shifted incumbent, the unperturbed route guesses and both sampled CEM generations
    compete under the identical ensemble feasibility test used by library selection.
    """
    def __init__(self,model,case,zone,budget,method="mpc",seed=0,*,library_cadence=24,
                 mpc_cadence=4,population=16,iterations=2,margin=0.,deviation=.35,
                 routes=None,gains=None):
        if method not in ("mpc","library") or min(library_cadence,mpc_cadence,population,iterations)<=0:
            raise ValueError("invalid planner setup")
        self.model=model
        self.case=case
        self.zone=np.asarray(zone,dtype=np.float32)+np.array([-margin,-margin,margin,margin])
        self.budget=budget
        self.method=method
        self.rng=np.random.default_rng(seed)
        self.cadence=mpc_cadence if method=="mpc" else library_cadence
        self.population=population
        self.iterations=iterations
        self.deviation=deviation
        self.routes=routes
        self.gains=gains
        self.points=None
        self.selected=None
        self.last={}
        self.start=-1
        self.cursor=None
        self.noise=None
        self.expected=None

    def setup(self,state):
        self.library_info=None
        if self.routes is None:
            self.library_info=route_library(self.case,state,k=4)
            self.routes=list(self.library_info.routes)
            # Preserve every unique geometric seed before adding distinct
            # feedback dynamics on the same paths for a fixed four-policy cost.
            distinct=self.routes.copy()
            self.gains=[[SPEED,LOOKAHEAD,BRAKE] for _ in distinct]
            alternatives=((1.55,.16,.50),(2.75,.28,.37),(1.85,.20,.46))
            for slot in range(4-len(distinct)):
                self.routes.append(distinct[slot%len(distinct)])
                self.gains.append(alternatives[slot//len(distinct)])
        self.points,self.lengths=pack_routes(self.routes)
        self.cursor=np.zeros(len(self.routes),dtype=np.int32)
        if self.gains is None:
            self.gains=np.tile([SPEED,LOOKAHEAD,BRAKE],(len(self.routes),1))
        self.gains=np.asarray(self.gains,dtype=np.float32)

    def act(self,state,exposure,step):
        if self.points is None:
            self.setup(state)
        elapsed=step-self.start
        deviation=0.
        if self.expected is not None:
            deviation=float(np.linalg.norm(np.asarray(state)[:2]-self.expected[min(elapsed,len(self.expected)-1)]))
        check=self.selected is None or elapsed>=self.cadence or deviation>self.deviation
        self.last=dict(checked=check,selected=self.selected,model_transitions=0,candidates=[],
                       fallback=False,deviation=deviation,available_routes=len(self.routes))
        if self.library_info:
            self.last.update(available_routes=len(self.library_info.routes),feedback_controllers=len(self.routes),
                             duplicated_geometry=len(self.routes)-len(self.library_info.routes),
                             duplicate_routes=self.library_info.duplicates,missing_routes=self.library_info.missing)
            if check:
                self.last["profiles"]=[dict(cells=route.cells,speed=float(g[0]),lookahead=float(g[1]),
                                            brake=float(g[2])) for route,g in zip(self.routes,self.gains)]
        if check:
            self.replan(state,exposure,step)
        if self.selected is None:
            self.last["fallback"]="abstain"
            return None
        # Keep every tracker aligned to actual state, allowing later re-selection.
        s=np.broadcast_to(state,(len(self.routes),4))
        act,self.cursor=track_batch(s,self.points,self.lengths,self.cursor,*self.gains.T)
        t=step-self.start
        correction=self.noise[t] if t<len(self.noise) else 0.
        return np.clip(act[self.selected]+correction,-1,1)

    def replan(self,state,exposure,step):
        route_ids=np.arange(len(self.routes))
        budget=self.budget-exposure
        horizon=self.case.horizon-step
        zero=np.zeros((len(route_ids),9,2),dtype=np.float32)
        incumbent=self.selected
        seed_ids=route_ids
        seeds=zero.copy()
        warm=np.zeros((9,2),dtype=np.float32)
        if self.method=="mpc" and incumbent is not None:
            used=min(max(0,step-self.start),len(warm))
            if used<len(warm):
                warm[:len(warm)-used]=self.noise[used:]
            seeds=np.concatenate((seeds,warm[None]))
            seed_ids=np.append(seed_ids,incumbent)

        def evaluate(ids,noise):
            result=forecast(self.model,state,self.points[ids],self.lengths[ids],self.cursor[ids],
                            self.gains[ids],noise,np.asarray(self.case.goal),self.zone,horizon)
            self.last["model_transitions"]+=result.model_transitions
            ranking,eligible=result.rank(budget)
            return result,ranking,eligible

        result,rank,eligible=evaluate(seed_ids,seeds)
        self.last["candidates"]=[detail(result,i,r,eligible) for i,r in enumerate(seed_ids)]
        def score(res,i,ok):
            times=np.where(res.arrival[:,i]>0,res.arrival[:,i],horizon+1)
            return (not bool(ok[i]),int(np.maximum(res.exposure[:,i]-budget,0).max()),
                    int((res.arrival[:,i]==0).sum()),int(times.max()),float(times.mean()),
                    float(res.exposure[:,i].mean()))
        i=rank[0]
        best_score=score(result,i,eligible)
        plan=(int(seed_ids[i]),seeds[i],detail(result,i,seed_ids[i],eligible))
        if self.method=="mpc":
            means=np.zeros((len(route_ids),3,2),np.float32)
            if incumbent is not None:
                means[incumbent]=warm.reshape(3,3,2).mean(axis=1)
            std=np.full_like(means,.32)
            for _ in range(self.iterations):
                ids=np.resize(route_ids,max(len(route_ids),self.population))
                blocks=np.clip(means[ids]+self.rng.normal(size=means[ids].shape)*std[ids],-.85,.85)
                noise=np.repeat(blocks,3,axis=1).astype(np.float32)
                result,rank,eligible=evaluate(ids,noise)
                for r in route_ids:
                    elite=[j for j in rank if ids[j]==r][:max(1,int(np.ceil(.25*(ids==r).sum())))]
                    means[r]=blocks[elite].mean(axis=0)
                    std[r]=np.maximum(.07,blocks[elite].std(axis=0))
                i=rank[0]
                diagnostic=detail(result,i,ids[i],eligible)
                self.last["candidates"].append(diagnostic)
                candidate_score=score(result,i,eligible)
                if candidate_score<best_score:
                    best_score=candidate_score
                    plan=(int(ids[i]),noise[i],diagnostic)
        route,self.noise,chosen=plan
        self.selected=route if chosen["eligible"] else None
        self.expected=np.asarray(chosen["predicted_xy"])
        self.start=step
        self.last.update(selected=self.selected,chosen=chosen)
