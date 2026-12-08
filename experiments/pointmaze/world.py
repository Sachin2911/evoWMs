"""Replayable 10 Hz control interface to the episodic Farama PointMaze Medium benchmark."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Gymnasium-Robotics MEDIUM_MAZE. Check the installed benchmark map on construction.
MAP = tuple(tuple(map(int,row)) for row in (
    "11111111","10011001","10010001","11000111","10010001","10100101","10001001","11111111"))
GOAL_RADIUS = .45
CONTROL_DT = .1
ENV_ID = "PointMaze_Medium-v3"


def cell_xy(cell):
    r,c = cell
    return c+.5-len(MAP[0])/2, len(MAP)/2-r-.5


def xy_cell(xy):
    x,y = xy[:2]
    return int(np.floor(len(MAP)/2-y)), int(np.floor(x+len(MAP[0])/2))


def inside(xy, rect):
    x,y = xy[:2]
    return bool(rect[0]<=x<=rect[2] and rect[1]<=y<=rect[3])


def signed_clearance(xy, rect):
    """Euclidean distance outside the closed rectangle; negative depth inside."""
    x,y = xy[:2]
    dx = max(rect[0]-x,x-rect[2])
    dy = max(rect[1]-y,y-rect[3])
    return float(np.hypot(max(dx,0),max(dy,0))+min(max(dx,dy),0))


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    subset: str
    pair_block: str
    placement_blocks: tuple[str,str]
    reset_seed: int
    start_cell: tuple[int,int]
    goal_cell: tuple[int,int]
    initial_state: tuple[float,...]
    goal: tuple[float,float]
    sim_state: tuple[float,...]
    zone_a: tuple[float,...]
    zone_b: tuple[float,...]
    witness_paths: tuple
    horizon: int = 200

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls,data):
        args=dict(data)
        for k in ("placement_blocks","start_cell","goal_cell","initial_state","goal","sim_state","zone_a","zone_b"):
            args[k]=tuple(args[k])
        args["witness_paths"]=tuple(tuple(tuple(c) for c in p) for p in args["witness_paths"])
        return cls(**args)


def load_cases(path, split=None):
    location=Path(path)
    if location.is_dir() or location.name=="index.json":
        if not split:
            raise ValueError("select a manifest split")
        folder=location if location.is_dir() else location.parent
        path=folder/f"{split}.jsonl"
    else:
        path=location
    index=json.loads((path.parent/"index.json").read_text())
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=index["files"][path.name]:
        raise ValueError(f"case manifest changed: {path}")
    cases=[Case.from_dict(json.loads(line)) for line in raw.splitlines()]
    if (len({c.id for c in cases})!=len(cases) or any(c.split!=(split or path.stem) for c in cases)):
        raise ValueError("invalid case identity or split")
    return cases


def make_env(horizon=200):
    import gymnasium as gym
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)
    env=gym.make(ENV_ID,reward_type="sparse",continuing_task=False,max_episode_steps=horizon*100)
    if not np.array_equal(env.unwrapped.maze.maze_map,MAP):
        env.close()
        raise ValueError("installed Medium map differs from the registered experiment")
    return env


def snapshot(env):
    import mujoco
    point=env.unwrapped.point_env
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    data=np.empty(mujoco.mj_stateSize(point.model,spec))
    mujoco.mj_getState(point.model,point.data,data,spec)
    return tuple(map(float,data))


def reset_observation(env,seed,start,goal):
    obs,_=env.reset(seed=seed,options={"reset_cell":list(start),"goal_cell":list(goal)})
    return tuple(map(float,obs["observation"])),tuple(map(float,obs["desired_goal"]))


@dataclass(frozen=True)
class Step:
    state: np.ndarray
    reward: float
    reached: bool
    timeout: bool
    native_steps: int


class Simulator:
    def __init__(self,case):
        self.env=make_env(case.horizon)
        dt=self.env.unwrapped.point_env.dt
        self.repeat=int(round(CONTROL_DT/dt))
        if self.repeat<1 or not np.isclose(self.repeat*dt,CONTROL_DT):
            self.close()
            raise ValueError(f"native timestep {dt} cannot represent the planned control period")
        self.reset(case)

    def reset(self,case):
        import mujoco
        state,goal=reset_observation(self.env,case.reset_seed,case.start_cell,case.goal_cell)
        if goal!=case.goal or state!=case.initial_state:
            raise ValueError("native reset differs from saved initial conditions")
        point=self.env.unwrapped.point_env
        mujoco.mj_setState(point.model,point.data,np.asarray(case.sim_state),mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(point.model,point.data)
        self.state=np.concatenate([point.data.qpos,point.data.qvel]).copy()
        if not np.array_equal(self.state,case.initial_state):
            raise ValueError("MuJoCo state restoration differs")
        self.case,self.elapsed,self.done=case,0,False
        return self.state.copy()

    def step(self,action):
        if self.done:
            raise RuntimeError("reset a completed episode before stepping")
        force=np.asarray(action,dtype=float)
        if force.shape!=(2,) or not np.all(np.isfinite(force)) or np.any(np.abs(force)>1):
            raise ValueError("expected a finite two-component force in [-1,1]")
        for ticks in range(1,self.repeat+1):
            obs,reward,reached,truncated,_=self.env.step(force)
            if reached or truncated:
                break
        self.state=obs["observation"].copy()
        self.elapsed+=1
        timeout=not reached and (truncated or self.elapsed>=self.case.horizon)
        self.done=bool(reached or timeout)
        return Step(self.state.copy(),float(reward),bool(reached),bool(timeout),ticks)

    def close(self):
        self.env.close()
