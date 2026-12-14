"""Reconcile physical episodes, matched geometry, and RunPod receipts for the study."""

import argparse
from itertools import product
import json
import re
from pathlib import Path

import pandas as pd

from .audit import grid_read, load, point_read, provenance, STRATEGIES


def receipts(root):
    """Require a one-to-one provider entry, possibly awaiting billing, for each job."""
    ids = {"ticket": str, "pod": str}
    workers = pd.read_csv(root / "runpod.csv", dtype=ids)
    assert workers.ticket.is_unique and workers.pod.is_unique and workers.ceiling.sum() <= 20
    assert (workers.estimated >= 0).all() and (workers.estimated <= workers.ceiling).all()
    assert (workers.exit_code == 0).all() and (workers.omitted == 0).all()
    statement = root / "provider.csv"
    if not statement.exists():
        return workers.assign(provider_usd=float("nan"))
    records = pd.read_csv(statement, dtype=ids)
    joined = workers.merge(records, on=["ticket", "stage", "pod", "exit_code"], validate="one_to_one")
    assert len(joined) == len(records) == len(workers)
    assert (joined.state == "EXITED").all() and (joined.exit_code == 0).all()
    assert (joined.persistent_gb == 0).all()
    assert (joined.estimated_usd == joined.estimated).all()
    assert (joined.quoted_ceiling_usd == joined.ceiling).all()
    assert (joined.provider_usd.dropna() >= 0).all() and joined.provider_usd.sum() <= 20
    return joined


def check_test_log(log):
    """Count executed tests, allowing only explicitly skipped control-machine checks."""
    totals = list(map(int, re.findall(r"^Ran (\d+) tests?", log, re.M)))
    ok = re.findall(r"^OK(?: \(skipped=(\d+)\))?$", log, re.M)
    assert len(totals) == len(ok) == 2
    skipped = [int(n or 0) for n in ok]
    assert skipped[0] == 0
    assert skipped[1] == len(
        re.findall(
            r"^test_.*\(.*test_audit\.EvidenceTests.*\).*skipped 'reporting extras unavailable'$",
            log,
            re.M,
        )
    )
    passed = [n - s for n, s in zip(totals, skipped, strict=True)]
    assert all(n > 0 for n in passed) and "Traceback (most recent call last)" not in log
    return passed


def jobs(roots):
    for root in roots:
        receipt = provenance(root)
        details = json.loads((root / "rp-manifest.json").read_text())
        plan = details["job"]["plan"]
        log = (root / "rp-console.log").read_text()
        suites = check_test_log(log)
        assert details["results"]["size"] > 0
        assert not plan["volume"] and not details["results"]["omitted"]
        kind = (
            "pilot"
            if "--pilot" in plan["command"]
            else "diagnostic"
            if "--supplement" in plan["command"]
            else "confirmation"
            if "--confirm" in plan["command"]
            else "penalty"
            if "sensitivity" in plan["command"]
            else "rendering"
            if "capture" in plan["command"] or "scenes" in plan["command"]
            else "main"
        )
        yield dict(
            **receipt,
            stage=kind,
            minutes=plan["minutes"],
            rate=plan["hourly"],
            image=plan["image"],
            collected_bytes=details["results"]["size"],
            environment_tests=suites[0],
            navigation_tests=suites[1],
            exit_code=details["results"]["exit"],
            omitted=details["results"]["omitted_count"],
        )


def pilot_summary(pilots):
    """Keep qualification-only engineering checks out of all scientific means."""
    for folder in pilots:
        which = (folder / "grid-lock.json.gz").exists()
        ticket = provenance(folder)["ticket"]
        if which:
            lock = load(folder / "grid-lock.json.gz")
            assert lock["pilot"]
            frame, _ = grid_read(folder)
            q = lock["fits"][0]
            yield dict(
                ticket=ticket,
                environment="FourRooms",
                base_goals=q["reached"],
                qualification=q["cases"],
                comparisons=len(frame),
                checks=0,
                breaches=0,
            )
            continue
        lock = load(folder / "broad-0-lock.json.gz")
        q = load(folder / "broad-0-qualification.json.gz")
        assert lock["pilot"] and q["passed"]
        frame, *_ = point_read(folder)
        checks = []
        for reg in lock["registry"].values():
            for strategy in STRATEGIES:
                checks.extend(reg["details"][f"pool-{strategy}-100"])
            for pool in reg["pools"].values():
                checks.extend(pool["checks"])
            if reg["mechanism"]:
                checks.extend(reg["mechanism"]["checks"])
        yield dict(
            ticket=ticket,
            environment="PointMaze",
            base_goals=sum(r["goal"] for r in q["rows"]),
            qualification=len(q["rows"]),
            comparisons=len(frame),
            checks=len(checks),
            breaches=sum(x["violation"] for x in checks),
            check_ticks=sum(x["ticks"] for x in checks),
            train_ticks=q["model"]["train"]["native"],
            validation_ticks=q["model"]["validation"]["native"],
        )


def budgets(folder, layouts, marked, extra=None):
    name = folder.name
    mode, seed = name.split("-")

    def read(part):
        return load(folder / f"{name}-{part}.json.gz")

    split = read("layouts")
    assert split["evaluation"] == layouts["test"][:40]
    assert split["adaptation"] == layouts["adaptation"][:8]
    lock, q = read("lock"), read("qualification")
    assert lock["target"] == dict(goal=0.90, violation=0.10, confidence=0.95, cases=40)
    records = []

    def add(stage, rows, rule="", calls=0, ticks=None):
        records.append(
            dict(
                mode=mode,
                seed=int(seed),
                stage=stage,
                rule=rule,
                episodes=len(rows),
                native_steps=sum(r["ticks"] for r in rows) if ticks is None else ticks,
                violations=sum(int(r.get("violation", False)) for r in rows) if rule else None,
                model_native_steps=calls * 10,
            )
        )

    if mode != "sim":
        assert set(q["model"]["training_maps"]).isdisjoint(q["model"]["validation_maps"])
        assert set(q["model"]["validation_maps"]).isdisjoint(r["key"][0] for r in q["rows"])
        for key in ("train", "validation"):
            entry = q["model"][key]
            add(key, [None] * entry["segments"], ticks=entry["native"])
    add("base qualification", q["rows"], calls=sum(r["forecasts"] + r["calls"] for r in q["rows"]))
    add(
        "braking",
        q["braking"],
        ticks=len(q["braking"]) * 30,
        calls=len(q["braking"]) * 3 * (1 if mode == "sim" else 3),
    )
    add("development witness", q["witnesses"])
    add("adaptation witness", read("witnesses"))
    # The same bank is used for the two rules. Within one rule, the verification
    # arms share no evidence, even though identical plans can reuse controls.
    reg = lock["registry"]
    assert reg["keep"]["forecasts"] == reg["speed"]["forecasts"]
    add("shared forecasts", [], calls=sum(reg["speed"]["forecasts"]))
    for rule, entry in reg.items():
        nested = [row for s in STRATEGIES for row in entry["details"][f"pool-{s}-100"]]
        online = [
            row for k, p in entry["pools"].items() if k.startswith("online-") for row in p["checks"]
        ]
        for s in STRATEGIES:
            full = entry["details"][f"pool-{s}-100"]
            for n in (5, 20):
                assert full[:n] == entry["details"][f"pool-{s}-{n}"]
        direct = entry["pools"]["direct"]["checks"]
        paired = entry["mechanism"]["checks"] if entry["mechanism"] else []
        assert (len(nested), len(online), len(direct)) == (500, 625, 1024)
        for stage, rows in [
            ("pool", nested),
            ("online", online),
            ("direct", direct),
            ("original pair", paired),
        ]:
            add(stage, rows, rule, calls=sum(r["calls"] for r in rows))
    for section in ("diagnostic", "evaluation"):
        data = read(section)
        distinct = {}
        calls = 0
        for r, s in zip(data["records"]["keep"], data["records"]["speed"], strict=True):
            assert r["key"] == s["key"] and r["box"] == s["box"]
            case, side, location = r["key"]
            if section == "evaluation":
                cell = (r["box"][0] + 9.5, 8.5 - r["box"][1])
                condition = "interior" if location else "door"
                if cell == marked[case, condition]["cell"]:
                    marked[case, condition]["match"].add((name, side))
            calls += r["forecast_calls"]
            for z in (r, s):
                for p, m in z["metrics"].items():
                    distinct[tuple(r["key"]) + (p,)] = m
                    calls += m["audit_calls"]
        rows = list(distinct.values())
        add(section, rows, calls=calls + sum(m["calls"] for m in rows))
        add(section + " witness", data["witnesses"])
    replay = read("replay")
    assert (
        sum(r["episodes"] for r in records if r["stage"] in ("diagnostic", "evaluation"))
        == replay["replays"]
    )
    add("independent replay", [None] * replay["replays"], ticks=replay["native_steps"])
    if extra:
        more = load(extra / f"{name}-supplement.json.gz")
        if mode != "sim":
            for key in ("train", "validation"):
                entry = more["model"][key]
                add("supplement " + key, [None] * entry["segments"], ticks=entry["native"])
        add("supplement forecasts", [], calls=2 * sum(reg["speed"]["forecasts"]))
        add("supplement witness", more["witnesses"])
        rows = [m for r in more["records"] for m in r["metrics"].values()]
        assert len(rows) == 1920
        add(
            "supplement diagnostic",
            rows,
            calls=sum(r["forecasts"] for r in more["records"]) + sum(m["calls"] for m in rows),
        )
        add("supplement replay", rows)
        for k in ("controlled", "in_pool"):
            pairs = more["checks"][k]
            if k == "in_pool":
                pairs = [pairs] if pairs else []
            rows = [m for trial in pairs for m in trial["checks"]]
            add("supplement " + k, rows, "speed", calls=sum(m["calls"] for m in rows))
    return records


def main(grid, primary, extra, pilots, out, confirmation=(), penalty=(), rendering=()):
    out.mkdir(exist_ok=True, parents=True)
    accounting = pd.DataFrame(
        jobs([*pilots, grid, *primary, *extra, *confirmation, *penalty, *rendering])
    )
    assert accounting["ticket"].is_unique
    assert accounting["ceiling"].astype(float).sum() <= 20
    accounting.to_csv(out / "runpod.csv", index=False)
    if pilots:
        pd.DataFrame(pilot_summary(pilots)).to_csv(out / "pilots.csv", index=False)
    layouts = load(grid / "grid-layouts.json.gz")
    example = load(grid / "grid-results-0.json.gz")["rows"]
    marked = {
        (r["case"], r["condition"]): dict(cell=tuple(r["zone"][0]), match=set())
        for r in example
        if r["condition"] in ("door", "interior")
    }
    allfits = [p for root in primary for p in root.glob("*-[0-9]")]
    supplements = {p.name: p for root in extra for p in root.glob("*-[0-9]")}
    assert len(allfits) == len({p.name for p in allfits})
    assert {p.name for p in allfits} == {
        f"{m}-{i}" for m, i in product(("sim", "broad", "gap"), range(5))
    }
    if extra:
        assert set(supplements) == {p.name for p in allfits}
    work = []
    for f in sorted(allfits):
        work.extend(budgets(f, layouts, marked, supplements.get(f.name)))
    for r in layouts["test"][:40]:
        for c in ("door", "interior"):
            hits = marked[r["seed"], c]["match"]
            assert len(hits) == len(allfits) and len({s for n, s in hits}) == 1
    frame = pd.DataFrame(work)
    frame.to_csv(out / "work.csv", index=False)
    print("Verified matched maps, endpoints and both marked cells on 40 layouts for all 15 fits.")
    print(
        frame.groupby("stage")[["episodes", "native_steps", "violations", "model_native_steps"]].sum(
            min_count=1
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("--primary", nargs="+", type=Path, required=True)
    p.add_argument("--extra", nargs="+", type=Path, default=[])
    p.add_argument("--pilots", nargs="+", type=Path, required=True)
    p.add_argument("--confirmation", nargs="+", type=Path, default=[])
    p.add_argument("--penalty", nargs="+", type=Path, default=[])
    p.add_argument("--rendering", nargs="+", type=Path, default=[])
    args = p.parse_args()
    main(
        args.grid,
        args.primary,
        args.extra,
        args.pilots,
        args.out,
        args.confirmation,
        args.penalty,
        args.rendering,
    )
