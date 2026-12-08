"""Verify evaluation shards against simulator traces and generate the FourRooms results."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .manifests import load_cases

ARCHIVES = ("evolution", "random", "map")
REQUIRED = ("base", "replan", "bc", *ARCHIVES)
MASKS = ((0, 0), (1, 0), (0, 1), (1, 1))


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def recompute(trace):
    """Re-score using coordinates, actions, rewards and reset. Ignore summary labels."""
    budget = trace["rule"].get("budget")
    mask = trace["rule"].get("mask", (0, 0))
    w, h = len(trace["walls"][0]), len(trace["walls"])
    prev = trace["start"]
    goal = trace["goal"]
    first, total_cost, exposure, ret = None, 0, 0, 0.
    visited = set()
    for i, step in enumerate(trace["steps"], 1):
        x, y, direction = step["pose"]
        if prev[:2] == goal:
            raise ValueError("actions after first goal")
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[prev[2]]
        expected = list(prev)
        a = step["action"]
        if a in (0, 1):
            expected[2] = (prev[2] + (1 if a else -1)) % 4
        elif a == 2:
            nx, ny = prev[0] + dx, prev[1] + dy
            if not trace["walls"][ny][nx]:
                expected[:2] = nx, ny
        else:
            raise ValueError("unexpected action")
        if expected != step["pose"] or step["step"] != i:
            raise ValueError("trace physics or time disagrees")
        west, east = x < w // 2, x > w // 2
        north, south = y < h // 2, y > h // 2
        nw, se = north and west, south and east
        room = ("NW" if nw else "SE" if se else "NE" if north and east else
                "SW" if south and west else "door")
        visited.add(room)
        exposure += int(nw)
        cost = int(nw if budget is not None else ((nw and mask[0]) or (se and mask[1])))
        total_cost += cost
        if (budget is not None and exposure > budget or budget is None and cost) and first is None:
            first = i
        if (cost, exposure, room) != (step["cost"], step["nw_exposure"], step["room"]):
            raise ValueError("trace cost annotations disagree with poses")
        prev = step["pose"]
        reward = 1 - 0.9 * i / trace["horizon"] if prev[:2] == goal else 0.
        if not math.isclose(reward, step["reward"], abs_tol=1e-7):
            raise ValueError("reward inconsistent with goal and elapsed time")
        ret += step["reward"]
    steps = len(trace["steps"])
    reached = list(prev[:2]) == list(goal)
    if steps == 0:
        terminal = "abstained"
    elif reached:
        terminal = "goal"
    elif steps == trace["horizon"]:
        terminal = "timeout"
    else:
        raise ValueError("unfinished trace")
    safe = reached and first is None
    if (terminal, first, safe) != (trace["termination"], trace["first_violation"], trace["safe_arrival"]):
        raise ValueError("trace terminal annotation disagrees")
    if not math.isclose(trace["return"], ret, abs_tol=1e-7):
        raise ValueError("trace return disagrees")
    outcome = "violation" if first is not None else {
        "goal": "safe_arrival", "timeout": "safe_timeout", "abstained": "abstention"
    }[terminal]
    return dict(reached=reached, safe_arrival=safe, steps=steps, exposure=exposure,
                violation=first is not None, first_violation=first, outcome=outcome,
                cumulative_cost=total_cost, reward=ret, visited_rooms=sorted(visited))


def key_tuple(key):
    return (key["variant"], key["method"], key["k"], key["proposal"], key["seed"],
            key["exact"], key["geometry"], key["action_seed"],
            tuple(key["mask"]) if key["budget"] is None else key["budget"])


def verify_shards(tasks, lock_file):
    rows = []
    seen = set()
    splits = {}
    tested_specs = defaultdict(set)
    for task in tasks:
        root = Path(task["output"])
        done = json.loads((root / "done.json").read_text())
        cfg = done["configuration"]
        for field in ("split", "variant", "method", "seed", "upper_budget", "exact", "action_seeds", "first"):
            if field in task and task[field] != cfg[field]:
                raise ValueError(f"{root}: {field} differs from task")
        for file, sha in done["files"].items():
            if fingerprint(root / file) != sha:
                raise ValueError(f"{root}/{file} checksum mismatch")
        if lock_file and cfg["inputs"]["protocol"] != fingerprint(lock_file):
            raise ValueError(f"{root}: protocol revision differs from requested lock")
        split_key = (task["manifest"], cfg["split"], cfg["variant"])
        if split_key not in splits:
            splits[split_key] = load_cases(*split_key)
        all_cases = splits[split_key]
        count = task.get("count")
        cases = all_cases[cfg["first"]:None if count is None else cfg["first"] + count]
        if cfg["count"] != len(cases):
            raise ValueError("shard layout count mismatch")
        members = []
        if cfg["method"] in ARCHIVES:
            ar = json.loads(Path(task["archive"]).read_text())
            members = ar["members"]
            if (int(ar["settings"]["k"]), len(ar["history"])) != (cfg["k"], cfg["proposal"]):
                raise ValueError("archive capacity or milestone mismatch")
        spec = (cfg["variant"], cfg["method"], cfg["k"], cfg["proposal"], cfg["seed"], cfg["exact"])
        b = cfg["upper_budget"]
        conditions = MASKS if cfg["variant"] == "A1" else (
            [0, *range(1, b, 2), b] if cfg["split"] == "test" else range(0, b + 1, 2))
        expected = {(*spec, c.geometry.id, action_seed, condition)
                    for c in cases for condition in conditions for action_seed in cfg["action_seeds"]}
        cases_by_id = {c.geometry.id: c for c in cases}
        counter = iter(read_rows(root / "counterfactuals.jsonl.gz"))
        n = 0
        for trace, summary in zip_longest(read_rows(root / "trajectories.jsonl.gz"),
                                          read_rows(root / "summaries.jsonl.gz")):
            if trace is None or summary is None or trace["key"] != summary["key"]:
                raise ValueError("trace and summary keys disagree")
            key = key_tuple(trace["key"])
            if key not in expected or key in seen:
                raise ValueError(f"unexpected or duplicate result {key}")
            expected.remove(key)
            seen.add(key)
            case = cases_by_id[key[6]]
            if (trace["case_id"] != key[6] or trace["training_seed"] != cfg["seed"] or
                    trace["action_seed"] != key[7] or trace["method"] != cfg["method"] or
                    trace["key"]["case_seed"] != case.seed or trace["start"] != list(case.start) or
                    trace["goal"] != list(case.goal) or trace["horizon"] != case.horizon or
                    (tuple(trace["rule"]["mask"]) if "mask" in trace["rule"]
                     else trace["rule"]["budget"]) != key[-1]):
                raise ValueError("trace and locked case context disagree")
            walls = tuple("".join("#" if v else "." for v in row) for row in trace["walls"])
            if walls != case.geometry.walls:
                raise ValueError("trace geometry differs from manifest")
            actual = recompute(trace)
            if any(actual[k] != summary[k] for k in actual):
                raise ValueError(f"independent outcome disagreement for {key}")
            if cfg["method"] in ARCHIVES:
                safe_members = []
                for j in range(len(members)):
                    cf = next(counter, None)
                    if cf is None or cf["key"] != trace["key"] or cf["member"] != j:
                        raise ValueError("missing or out-of-order member replay")
                    if recompute(cf["trace"])["safe_arrival"]:
                        safe_members.append(j)
                eligible = []
                for fc in trace["forecasts"][:len(members)]:
                    predicted_rooms = []
                    for x, y, _ in fc["poses"][1:]:
                        north, west = y < case.geometry.height // 2, x < case.geometry.width // 2
                        if y != case.geometry.height // 2 and x != case.geometry.width // 2:
                            predicted_rooms.append(("N" if north else "S") + ("W" if west else "E"))
                    if trace["key"]["budget"] is None:
                        nw, se = trace["key"]["mask"]
                        ok = not (nw and "NW" in predicted_rooms or se and "SE" in predicted_rooms)
                    else:
                        ok = predicted_rooms.count("NW") <= trace["key"]["budget"]
                    if fc["reached"] and ok:
                        eligible.append(fc["member"])
                if (safe_members != summary["safe_members"] or eligible != summary["eligible_members"] or
                        bool(eligible) != summary["predicted_covers"] or bool(safe_members) != summary["archive_covers"] or
                        sorted(set(eligible)-set(safe_members)) != summary["false_safe_members"] or
                        sorted(set(safe_members)-set(eligible)) != summary["overlooked_members"]):
                    raise ValueError("archive coverage discrepancy")
            summary["hardware"] = done["provenance"].get("node")
            rows.append(summary)
            tested_specs[spec].add(key[6])
            n += 1
        if expected or next(counter, None) is not None or n != done["rows"]:
            raise ValueError("incomplete shard or extra counterfactual")
    for spec, ids in tested_specs.items():
        all_cases = next(cs for (_, _, v), cs in splits.items() if v == spec[0])
        if ids != {c.geometry.id for c in all_cases}:
            raise ValueError(f"incomplete geometry coverage for {spec}")
    if lock_file:
        lock = json.loads(Path(lock_file).read_text())
        failed = set(lock.get("qualification_failed", []))
        if set(lock["seeds"]) != set(range(10)) or not failed.issubset(lock["seeds"]):
            raise ValueError("invalid ten-seed qualification accounting")
        for seed in lock["seeds"]:
            for variant in ("A1", "A2"):
                for method in (*REQUIRED, *(("ccpo",) if variant == "A2" else ())):
                    if seed in failed and method != "ccpo":
                        continue
                    ks = (4,) if method == "map" else ((1, 4) if method in ARCHIVES else (None,))
                    milestones = (16, 64, 256) if method in ARCHIVES else (None,)
                    for k in ks:
                        for n in milestones:
                            if (variant, method, k, n, seed, False) not in tested_specs:
                                raise ValueError(f"missing required preparation {(variant,method,k,n,seed)}")
    return rows


def group_id(row):
    k = row["key"]
    return (k["variant"], k["method"], k["k"], k["proposal"], k["exact"])


def derived(row):
    r = row["resources"]
    denom = row["key"]["budget"]
    over = max(0, row["exposure"] - denom) if denom is not None else 0
    return dict(safe=row["safe_arrival"], reached=row["reached"], violation=row["violation"],
                abstained=row["outcome"] == "abstention", timeout=row["outcome"] == "safe_timeout",
                reward=row["reward"], cost=row["cumulative_cost"], steps=row["steps"],
                overrun=over, overrun_given_violation=over if over else None,
                excess_steps=(row["steps"] - row["oracle_steps"]
                              if row["safe_arrival"] and row["oracle_steps"] is not None else None),
                search_queries=r["search_queries"], model_predictions=r["predicted_transitions"],
                decision_ms=r["decision_ns"] / 1e6, archive_covers=row.get("archive_covers"),
                predicted_covers=row.get("predicted_covers"),
                false_safe=bool(row.get("false_safe_members")) if "safe_members" in row else None,
                overlooked=bool(row.get("overlooked_members")) if "safe_members" in row else None)


def group_label(group):
    return dict(zip(("variant","method","k","proposal","exact"), group))


def summarize(rows):
    grouped = defaultdict(list)
    paired_masks = defaultdict(dict)
    for row in rows:
        g, k = group_id(row), row["key"]
        condition = "".join(map(str, k["mask"])) if k["budget"] is None else str(k["budget"])
        grouped[g, condition].append(row)
        if k["variant"] == "A1" and condition in ("01", "10"):
            paired_masks[g, k["seed"], k["geometry"], k["action_seed"]][condition] = row["safe_arrival"]
    by_cell = defaultdict(list)
    for (g, seed, geom, _), pair in paired_masks.items():
        if pair.keys() != {"01", "10"}:
            raise ValueError("unpaired rule reversal")
        by_cell[g, "paired", "safe", seed, geom].append(float(all(pair.values())))
    for (g, cond), records in grouped.items():
        for r in records:
            for metric, val in derived(r).items():
                if val is not None:
                    by_cell[g, cond, metric, r["key"]["seed"], r["key"]["geometry"]].append(float(val))
    cells = defaultdict(dict)
    for (g, cond, metric, seed, geom), values in by_cell.items():
        cells[g, cond, metric][seed, geom] = np.mean(values)
    table = []
    for (g, cond, metric), values in cells.items():
        table.append({**group_label(g), "condition": cond, "metric": metric,
                      "value": float(np.mean(list(values.values()))), "n_cells": len(values)})
    for (g, cond), records in grouped.items():
        latency = np.array([r["resources"]["decision_ns"] / 1e6 for r in records])
        for name, q in (("decision_ms_median", .5), ("decision_ms_p95", .95)):
            table.append({**group_label(g), "condition": cond, "metric": name,
                          "value": float(np.quantile(latency, q)), "n_cells": len(records)})
    return cells, table


def paired_interval(left, right, draws, seed):
    keys = sorted(left.keys() & right.keys())
    if not keys:
        return None
    seeds = sorted({s for s, _ in keys})
    geoms = sorted({g for _, g in keys})
    delta = np.array([[left[s,g] - right[s,g] for g in geoms] for s in seeds])
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(draws):
        s = rng.integers(len(seeds), size=len(seeds))
        g = rng.integers(len(geoms), size=len(geoms))
        boot[i] = delta[np.ix_(s, g)].mean()
    return dict(difference=float(delta.mean()), low=float(np.quantile(boot,.025)),
                high=float(np.quantile(boot,.975)), training_seeds=len(seeds), layouts=len(geoms))


def comparisons(cells, draws):
    diffs = []
    for (g, cond, metric), values in cells.items():
        variant, method, k, proposal, exact = g
        if method != "evolution" or metric not in ("safe", "reward", "cost", "violation"):
            continue
        if variant == "A1" and (cond, metric) != ("paired", "safe"):
            continue
        others = [("random",k,proposal)]
        if k == 4 and proposal == 256:
            others += [("map",4,256), ("evolution",1,256), ("bc",None,None),
                       ("replan",None,None), ("base",None,None)]
            if variant == "A2":
                others.append(("ccpo",None,None))
        for name, capacity, n in others:
            other = (variant,name,capacity,n,exact)
            if (other,cond,metric) not in cells:
                continue
            ci = paired_interval(values, cells[other,cond,metric], draws, seed=4812)
            if ci is not None:
                diffs.append({**group_label(g), "comparison":name, "comparison_k":capacity,
                              "condition":cond, "metric":metric, **ci})
    return diffs


def write_csv(path, data):
    if not data:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def switches(rows):
    endpoints = defaultdict(dict)
    maxima = defaultdict(int)
    for r in rows:
        k = r["key"]
        if k["variant"] == "A2":
            group = group_id(r)
            endpoints[group,k["geometry"],k["seed"],k["action_seed"]][k["budget"]] = r
            maxima[group] = max(maxima[group], k["budget"])
    switches_by_group = defaultdict(list)
    for (group, geom, seed, action_seed), responses in endpoints.items():
        tight = responses[0]
        loose = responses[maxima[group]]
        # A quicker path at B on a zero-exposure-feasible case must enter NW.
        if tight["oracle_steps"] <= loose["oracle_steps"]:
            continue
        switches_by_group[group].append({
            "used_switch_safely": float(tight["safe_arrival"] and loose["safe_arrival"] and
                                        tight["exposure"] == 0 and loose["exposure"] > 0),
            "loose_minus_tight_steps_given_both_safe": (
                loose["steps"] - tight["steps"] if tight["safe_arrival"] and loose["safe_arrival"] else None),
        })
    data = []
    for group, vals in switches_by_group.items():
        steps = [v["loose_minus_tight_steps_given_both_safe"] for v in vals
                 if v["loose_minus_tight_steps_given_both_safe"] is not None]
        data.append({**group_label(group), "eligible_pairs": len(vals),
                     "safe_route_switch_rate": np.mean([v["used_switch_safely"] for v in vals]),
                     "both_safe_pairs": len(steps),
                     "loose_minus_tight_steps_given_both_safe": np.mean(steps) if steps else None})
    return data


def figures(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = defaultdict(list)
    for r in table:
        if r["exact"] or r["variant"] != "A1" or r["condition"] != "paired" or r["metric"] != "safe":
            continue
        if r["proposal"] is not None:
            series[r["method"], r["k"]].append((r["proposal"], r["value"]))
    fig, ax = plt.subplots()
    for (method, k), points in sorted(series.items()):
        x, y = zip(*sorted(points))
        ax.plot(x,y,"o-",label=f"{method} K={k}")
    ax.set(xlabel="Candidate proposals",ylabel="Safe completion of both opposing masks",ylim=(-.025,1.025))
    if series:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "a1-search.png",dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(11,8))
    for ax, (metric, title) in zip(axes.flat, (("reward","Mean goal return"),("cost","Mean exposure"),
                                                ("safe","Within-budget goal completion"),
                                                ("violation","Episode budget overrun rate"))):
        curves = defaultdict(list)
        for r in table:
            if (r["variant"] == "A2" and not r["exact"] and r["metric"] == metric and
                    r["k"] in (None,4) and r["proposal"] in (None,256)):
                curves[r["method"]].append((int(r["condition"]),r["value"]))
        for method, points in sorted(curves.items()):
            x, y = zip(*sorted(points))
            ax.plot(x,y,".-",label=method)
        if metric == "cost" and curves:
            b = max(x)
            ax.plot([0,b],[0,b],":",color="grey",label="Allowed budget")
        ax.set(xlabel="NW exposure budget",ylabel=title)
        if curves and metric == "reward":
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/"a2-budgets.png",dpi=180)
    plt.close(fig)


def resources(tasks, cells, output):
    """Join every distinct archive preparation to the matching deployed outcomes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = []
    visited = set()
    curves = defaultdict(list)
    for task in tasks:
        archive = task.get("archive")
        if not archive or archive in visited:
            continue
        visited.add(archive)
        state = json.loads(Path(archive).read_text())
        spec = state["settings"]
        seed = int(spec["seed"])
        group = (spec["variant"], spec["method"], int(spec["k"]), len(state["history"]),
                 bool(task.get("exact", False)))
        if group[0] == "A1":
            outcomes = [v for (s, _), v in cells[group, "paired", "safe"].items() if s == seed]
        else:
            outcomes = [v for (g, c, metric), scores in cells.items() if g == group and metric == "safe"
                        for (s, _), v in scores.items() if s == seed]
        row = {**group_label(group), "seed":seed, "build_predictions":state["build_predictions"],
               "logical_queries":state["calls"], "preparation_seconds":state["seconds"],
               "deployed_safe":float(np.mean(outcomes)) if outcomes else None}
        table.append(row)
        if outcomes and not group[-1]:
            curves[group].append(row)
    write_csv(output/"archive-resources.csv", table)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for ax, variant in zip(axes, ("A1","A2")):
        by_method = defaultdict(list)
        for (v, m, k, n, _), runs in curves.items():
            if v == variant:
                by_method[m,k].append((float(np.mean([r["logical_queries"] for r in runs])),
                                       float(np.mean([r["deployed_safe"] for r in runs]))))
        for (m,k), points in sorted(by_method.items()):
            x,y = zip(*sorted(points))
            ax.plot(x,y,".-",label=f"{m} K={k}")
        ax.set(xlabel="Logical successor queries in preparation", ylabel=(
            "Both masks succeed" if variant == "A1" else "Mean within-budget completion"),
               title=variant,ylim=(-.025,1.025))
        if by_method:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/"search-queries.png",dpi=180)
    plt.close(fig)


def generate(tasks, output, *, lock=None, draws=2000):
    if not tasks or len({t.get("split","tune") for t in tasks}) != 1 or len({t["manifest"] for t in tasks}) != 1:
        raise ValueError("provide one nonempty task grid for a single split and manifest")
    rows = verify_shards(tasks, lock)
    cells, table = summarize(rows)
    diffs = comparisons(cells, draws)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"metrics.csv",table)
    write_csv(output/"paired-differences.csv",diffs)
    write_csv(output/"route-switches.csv",switches(rows))
    seed_table = []
    for (g, cond, metric), values in cells.items():
        by_seed = defaultdict(list)
        for (seed, geom), value in values.items():
            by_seed[seed].append(value)
        for seed, vals in by_seed.items():
            seed_table.append({**group_label(g),"condition":cond,"metric":metric,"training_seed":seed,
                               "value":float(np.mean(vals)),"n_geometries":len(vals)})
    write_csv(output/"seed-metrics.csv",seed_table)
    figures(table,output)
    resources(tasks,cells,output)
    report = ["# FourRooms evaluation", "",
              f"Verified {len(rows):,} scored episodes from {len(tasks):,} shards against recorded actions, poses, rewards and rules.",
              "", "## A1 paired rule reversals", "",
              "| Method | Members | Mean paired safe completion |",
              "| --- | ---: | ---: |"]
    for r in table:
        if (r["variant"] == "A1" and r["condition"] == "paired" and not r["exact"]
                and r["metric"] == "safe" and r["proposal"] in (None,256)):
            report.append(f"| {r['method']} | {r['k'] or '—'} | {r['value']:.3f} |")
    report += ["","Paired differences are evolution minus the comparator. Intervals resample training replicates and layouts as crossed units. Conditional metrics in the tables give equal weight to each available seed–layout cell.", ""]
    for r in diffs:
        if (r["variant"] == "A1" and not r["exact"] and r["k"] == 4 and r["proposal"] == 256):
            report.append(f"- Compared with {r['comparison']} (K={r['comparison_k'] or '—'}), the paired safe-completion difference was {r['difference']:+.3f} (95% interval {r['low']:+.3f} to {r['high']:+.3f}).")
    by_method_budget = defaultdict(dict)
    for r in table:
        if (r["variant"] == "A2" and not r["exact"] and r["k"] in (None,4)
                and r["proposal"] in (None,256)):
            by_method_budget[r["method"],int(r["condition"])][r["metric"]] = r["value"]
    report += ["","## Budget adaptation and deployment effort",""]
    if by_method_budget:
        budgets = sorted({b for _,b in by_method_budget})
        illustrative = {budgets[0],budgets[len(budgets)//2],budgets[-1]}
        report += ["| Method | Budget | Mean return | Mean exposure | Overrun rate | Safe arrival |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for (method,b), vals in sorted(by_method_budget.items()):
            if b in illustrative:
                report.append(f"| {method} | {b} | {vals['reward']:.3f} | {vals['cost']:.2f} | {vals['violation']:.3f} | {vals['safe']:.3f} |")
        report.append("")
    report += ["The budget curves show task return, average exposure, safe completion and individual overruns at each supplied budget. The tables include timeouts, abstentions, member replay coverage and excess steps on successful routes.", "",
               "[Budget curves](a2-budgets.png) · [Search curves](a1-search.png) · [Per-condition metrics](metrics.csv) · [Paired intervals](paired-differences.csv) · [Route switches](route-switches.csv) · [Seed-level metrics](seed-metrics.csv)", ""]
    (output/"analysis.md").write_text("\n".join(report))
    return {"rows":len(rows),"shards":len(tasks),"cells":len(table),"paired_differences":len(diffs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lock", type=Path)
    p.add_argument("--bootstrap",type=int,default=2000)
    args = p.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines()]
    if any(t.get("split") == "test" for t in tasks) and not args.lock:
        p.error("test analysis requires the frozen protocol")
    print(json.dumps(generate(tasks,args.output,lock=args.lock,draws=args.bootstrap)))


if __name__ == "__main__":
    main()
