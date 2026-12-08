"""Map-based route construction and shared continuous feedback tracker."""
from dataclasses import dataclass

import numpy as np

from .world import MAP, cell_xy, xy_cell

FREE=tuple((r,c) for r,row in enumerate(MAP) for c,v in enumerate(row) if v==0)
NEIGHBORS={p:tuple(sorted(q for q in FREE if abs(q[0]-p[0])+abs(q[1]-p[1])==1)) for p in FREE}
EDGES=tuple((p,q) for p in FREE for q in NEIGHBORS[p] if p<q)
EDGE_INDEX={edge:i for i,edge in enumerate(EDGES)}
SPEED=2.2
LOOKAHEAD=.22
BRAKE=.4


def path_edges(path):
    return frozenset(tuple(sorted((a,b))) for a,b in zip(path,path[1:]))


def simple_paths(start,goal):
    """All loopless 4-neighbour paths on the small published map."""
    if start not in NEIGHBORS or goal not in NEIGHBORS:
        raise ValueError("route endpoints must be free map cells")
    found=[]
    pending=[(start,)]
    while pending:
        path=pending.pop()
        if path[-1]==goal:
            found.append(path)
            continue
        pending.extend(path+(q,) for q in NEIGHBORS[path[-1]] if q not in path)
    return sorted(found,key=lambda p:(len(p),p))


@dataclass(frozen=True)
class Route:
    cells: tuple
    waypoints: tuple


def make_route(path,position,goal):
    # A return to the first cell centre can be needed after reselecting midway.
    # Reset offsets are inside the first cell, so the next centre is directly visible.
    points=(tuple(position[:2]),*(cell_xy(c) for c in path[1:-1]),tuple(goal))
    return Route(tuple(path),points)


@dataclass(frozen=True)
class Library:
    routes: tuple
    available: int
    duplicates: int
    missing: int


def route_library(case,position=None,k=4):
    if k<1:
        raise ValueError("positive library capacity required")
    position=case.initial_state if position is None else position
    paths=simple_paths(xy_cell(position),case.goal_cell)
    unique=list(dict.fromkeys(paths))
    edges={p:path_edges(p) for p in unique}
    chosen=unique[:1]
    pending=unique[1:]
    while pending and len(chosen)<k:
        def key(path):
            own=edges[path]
            nearest=min(len(own^edges[p])/max(1,len(own|edges[p])) for p in chosen)
            return -nearest,len(path),path
        pick=min(pending,key=key)
        chosen.append(pick)
        pending.remove(pick)
    return Library(tuple(make_route(p,position,case.goal) for p in chosen),len(unique),
                   len(paths)-len(unique),k-len(chosen))


def geometric_routes(case,position=None,k=4):
    return list(route_library(case,position,k).routes)


def weighted_route(case,weights,position=None):
    weights=np.asarray(weights)
    if weights.shape!=(len(EDGES),) or not np.all(np.isfinite(weights)) or np.any(weights<=0):
        raise ValueError("provide a positive finite weight for each map edge")
    position=case.initial_state if position is None else position
    paths=simple_paths(xy_cell(position),case.goal_cell)
    def cost(p):
        return sum(weights[EDGE_INDEX[e]] for e in sorted(path_edges(p))),len(p),p
    return make_route(min(paths,key=cost),position,case.goal)


def witness_routes(case):
    return tuple(make_route(p,case.initial_state,case.goal) for p in case.witness_paths)


def pack_routes(routes):
    lengths=np.asarray([len(r.waypoints) for r in routes],dtype=int)
    if not len(lengths) or np.any(lengths<2):
        raise ValueError("empty route or no waypoints")
    points=np.empty((len(routes),max(lengths),2),dtype=float)
    for i,route in enumerate(routes):
        points[i,:lengths[i]]=route.waypoints
        points[i,lengths[i]:]=route.waypoints[-1]
    return points,lengths


def track_batch(states,points,lengths,indices,speed=SPEED,lookahead=LOOKAHEAD,brake=BRAKE):
    """Advance each tracker by at most one waypoint; all inputs use SI/control-interface units."""
    states=np.asarray(states)
    points=np.asarray(points)
    lengths=np.asarray(lengths)
    indices=np.asarray(indices,dtype=int)
    rows=np.arange(len(states))
    # Index zero is the saved start; do not reverse toward it on first use.
    current=np.minimum(np.maximum(1,indices),lengths-1)
    distance=np.linalg.norm(points[rows,current]-states[:,:2],axis=1)
    current=np.minimum(current+(distance<=np.asarray(lookahead)),lengths-1)
    delta=points[rows,current]-states[:,:2]
    distance=np.linalg.norm(delta,axis=1)
    desired=delta*np.minimum(5.,np.asarray(speed)/np.maximum(distance,1e-10))[:,None]
    force=np.asarray(brake)*(desired-states[:,2:]) if np.ndim(brake)==0 else np.asarray(brake)[:,None]*(desired-states[:,2:])
    return np.clip(force,-1.,1.),current
