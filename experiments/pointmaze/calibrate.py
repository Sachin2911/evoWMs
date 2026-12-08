"""Assess the proposed even budget using only physical development witnesses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .dynamics import provenance, sha, write_json


def calibration(source):
    by_case = defaultdict(list)
    for row in json.loads(source.read_text()):
        by_case[row["case"]].append(row)
    if len(by_case)<24 or any(len(group)!=2 for group in by_case.values()):
        raise ValueError("Incomplete paired pilot witnesses")
    def winners(group,zone,budget):
        arrivals = {r["route"]:r["arrival"] for r in group if r["reached"] and r["exposure"][zone]<=budget}
        return {k for k,v in arrivals.items() if v==min(arrivals.values())}
    def flip(a,b):
        return bool(a and b and a.isdisjoint(b))
    grid = []
    for budget in range(2,22,2):
        row = {"budget":budget,"move_switches":0,"relax_switches":0,"detours_required":0}
        for group in by_case.values():
            strict = winners(group,0,0)
            relaxed = winners(group,0,budget)
            row["move_switches"] += flip(strict,winners(group,1,0))
            row["relax_switches"] += flip(strict,relaxed)
            row["detours_required"] += flip(strict,winners(group,0,10**9))
        grid.append(row)
    useful = [r["budget"] for r in grid if r["relax_switches"] and r["detours_required"]]
    return dict(cases=len(by_case),witness_sha256=sha(source),grid=grid,
                upper=6 if 6 in useful or not useful else min(useful),
                available=bool(useful),producer=provenance())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    args=p.parse_args()
    r=calibration(args.root/"witness-pilot/witnesses.json")
    write_json(args.root/"witness-pilot/calibration.json",r)
    print(json.dumps(r))
