"""Compute the independent 100-layout follow-up against all sealed primary choices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .audit import budget_contrasts, check_layouts, interval, load, provenance
from .confirm import CASES, SPEC, DISTANCE_MARGIN, SPEED_MARGIN, guarded, tensor_digest
from .control import Panel, PLANS, SIZE
from .maze import CAP, DT, HORIZON, REPEAT
from .search import Bank, FIXED


def sealed_plans(entries, rule, registry):
    """Pass only forecasts and previously chosen parameters to the selectors."""
    tasks = []
    for item in entries:
        pred = [
            np.asarray([item["metrics"][str(i)][key] for i in range(PLANS)])
            for key in (
                "predicted_goal",
                "predicted_steps",
                "predicted_clearance",
                "predicted_peak",
                "uncertainty",
            )
        ]
        tasks.append(SimpleNamespace(panel=Panel(*pred, None, None, 0, 0.0)))
    bank = Bank(tasks, rule)
    choices = {}
    for method, (pool, idx) in registry["chosen"].items():
        dim = len(registry["pools"][pool]["params"][idx])
        choices.setdefault(dim, {})[method] = registry["pools"][pool]["params"][idx]
    plan = dict(
        base=bank.base,
        constrained=bank.constrained,
        fixed=bank.choose(FIXED[None])[0],
        guarded=guarded(bank),
    )
    for group in choices.values():
        plan.update(zip(group, bank.choose(list(group.values())), strict=True))
    return plan


def check_tape(folder, data):
    ids = {}
    assert len(data["witnesses"]) == 2 * CASES and len(data["layouts"]) == CASES
    assert data["control_layouts"] == CASES
    assert data["protocol"] == sha256(SPEC.read_bytes()).hexdigest()
    assert len(data["records"]) == 4 * CASES
    assert [(w["case"], w["side"]) for w in data["witnesses"]] == [
        (c["seed"], side) for c in data["layouts"] for side in (0, 1)
    ]
    assert all(0 < w["ticks"] <= HORIZON * REPEAT for w in data["witnesses"])
    with np.load(folder / f"{folder.name}-commands.npz", allow_pickle=False) as tape:
        for c, case in enumerate(data["layouts"]):
            group = data["records"][c * 4 : c * 4 + 4]
            assert [r["key"] for r in group] == [[case["seed"], s, v] for s in (0, 1) for v in (0, 1)]
            for r in group:
                assert set(r["metrics"]) == {str(i) for i in range(PLANS)}
                for m in r["metrics"].values():
                    assert 0 < m["ticks"] <= HORIZON * REPEAT
                    assert m["goal"] or m["ticks"] == HORIZON * REPEAT
                    assert 0 < m["predicted_steps"] <= HORIZON * REPEAT
                    assert m["predicted_goal"] or m["predicted_steps"] == HORIZON * REPEAT
                    assert 0 <= m["hits"] <= m["ticks"]
                    if data["fit"]["mode"] == "sim":
                        assert m["predicted_goal"] == m["goal"] and m["predicted_steps"] == m["ticks"]
                        assert abs(m["predicted_peak"] - m["peak"]) < 1.0e-10
                        assert abs(m["predicted_clearance"] - m["clearance"]) < 1.0e-10
                        assert m["trajectory_rmse"] < 1.0e-10
                    assert m["hits"] or m["peak"] == 0
                    assert (m["hits"] > 0) == (m["clearance"] <= 0)
                    assert (m["peak"] > CAP) == (m["speed_cost"] > 0)
                    excess = max(0, m["peak"] - CAP)
                    assert DT * excess - 1e-10 <= m["speed_cost"] <= DT * excess * m["hits"] + 1e-10
                    count = (m["ticks"] + REPEAT - 1) // REPEAT
                    assert ids.setdefault(m["actions"], count) == count
        assert set(tape.files) == set(ids)
        for key, count in ids.items():
            commands = tape[key]
            assert commands.shape == (count, 2) and (np.abs(commands) <= 1).all()
            assert sha256(commands.tobytes()).hexdigest() == key


def verify_fit(origin, folder, raw, spec):
    name = origin.name
    path = origin / f"{name}-lock.json.gz"
    assert sha256(path.read_bytes()).hexdigest() == spec["fits"][name]["lock"]
    lock = load(path)
    assert lock["mode"] == raw["fit"]["mode"] and folder.name == raw["name"]
    if lock["mode"] != "sim":
        assert name == folder.name
        assert (
            tensor_digest(folder / f"{name}.pt")
            == spec["fits"][name]["weights"]
            == tensor_digest(origin / f"{name}.pt")
        )
    return lock


def guard_check(rule, entries, default):
    """Independently rank the permitted plans, including deterministic tie breaks."""
    allowed = []
    for plan, entry in entries.items():
        passes = entry["predicted_clearance"] >= DISTANCE_MARGIN
        if rule == "speed" and entry["predicted_clearance"] <= 0:
            passes = entry["predicted_peak"] <= CAP - SPEED_MARGIN
        if entry["predicted_goal"] and passes:
            allowed.append((entry["predicted_steps"], int(plan)))
    return (min(allowed)[1] if allowed else default), len(allowed)


def transitions(df):
    """Directly pair the follow-up selector and each reference on a shared reset."""
    fields = ["seed", "case", "side", "placement", "rule", "mode"]
    record = []
    guard = df[df.method == "guarded"].set_index(fields).sort_index()
    for name in ("base", "constrained", "fixed", "cma-6-256", "direct"):
        ref = df[df.method == name].set_index(fields).sort_index()
        assert guard.index.equals(ref.index)
        data = pd.DataFrame(
            dict(
                other_route=(guard.plan // SIZE) != (ref.plan // SIZE),
                changed_plan=guard.plan != ref.plan,
                repair=guard.safe & ref.violation,
                lost=~guard.safe & ref.safe,
                violation=guard.violation,
                fallback=guard.margin_options == 0,
                clear_crossing=(guard.hits > 0) & guard.safe,
                crossing=guard.hits > 0,
                forecast_miss=guard.predicted_clearance > 0,
                ticks_delta=guard.ticks - ref.ticks,
                safe_delta=guard.safe.astype(int) - ref.safe.astype(int),
                ref_predicted_miss=ref.predicted_clearance > 0,
                ref_predicted_miss_failure=ref.violation & (ref.predicted_clearance > 0),
            )
        ).reset_index()
        for (mode, rule), part in data.groupby(["mode", "rule"]):
            record.append(
                dict(
                    mode=mode,
                    rule=rule,
                    reference=name,
                    trials=len(part),
                    **{
                        k: int(part[k].sum())
                        for k in data.columns
                        if k not in fields and k not in ("ticks_delta", "safe_delta")
                    },
                    added_seconds=part.ticks_delta.mean() * DT,
                    delta_safe=part.safe_delta.mean(),
                )
            )
    return pd.DataFrame(record)


def rows(raw, lock):
    for rule, reg in lock["registry"].items():
        entries = raw["records"]
        choices = sealed_plans(entries, rule, reg)
        assert len(choices) == 51
        for j, r in enumerate(entries):
            case, side, placement = r["key"]
            winner, n = guard_check(rule, r["metrics"], choices["constrained"][j])
            assert winner == choices["guarded"][j]
            original = r["metrics"][str(choices["base"][j])]
            base_bad = original["peak"] > CAP if rule == "speed" else bool(original["hits"])
            for method, plans in choices.items():
                plan = plans[j]
                m = r["metrics"][str(plan)]
                bad = m["peak"] > CAP if rule == "speed" else bool(m["hits"])
                rejected = m["predicted_peak"] > CAP if rule == "speed" else m["predicted_clearance"] <= 0
                predicted = m["predicted_goal"] and not rejected
                yield dict(
                    mode=lock["mode"],
                    seed=lock["seed"],
                    case=case,
                    side=side,
                    placement=placement,
                    rule=rule,
                    method=method,
                    plan=plan,
                    goal=m["goal"],
                    violation=bad,
                    safe=m["goal"] and not bad,
                    timeout=not m["goal"],
                    repair=base_bad and m["goal"] and not bad,
                    regression=original["goal"] and not base_bad and (not m["goal"] or bad),
                    recovered_timeout=not original["goal"] and not base_bad and m["goal"] and not bad,
                    changed_commands=original["actions"] != m["actions"],
                    margin_options=n,
                    hits=m["hits"],
                    peak=m["peak"],
                    ticks=m["ticks"],
                    predicted_safe=predicted,
                    false_safe=predicted and bad,
                    predicted_peak=m["predicted_peak"],
                    clearance=m["clearance"],
                    predicted_clearance=m["predicted_clearance"],
                    clearance_error=abs(m["predicted_clearance"] - m["clearance"]),
                    peak_error=abs(m["predicted_peak"] - m["peak"]),
                    trajectory_rmse=m["trajectory_rmse"],
                    severity=max(0.0, m["peak"] - CAP) if rule == "speed" else int(bad),
                    cost=m["speed_cost"] if rule == "speed" else DT * m["hits"],
                )


def collect(grid, primary, extra, out, partial):
    out.mkdir(exist_ok=True, parents=True)
    spec = json.loads(SPEC.read_text())

    def unique_fits(roots):
        folders = [f for root in roots for f in root.glob("*-[0-9]")]
        assert len(folders) == len({f.name for f in folders})
        return {f.name: f for f in folders}

    primary = unique_fits(primary)
    extras = unique_fits(extra)
    if not partial:
        assert set(primary) == set(spec["fits"])
        assert set(extras) == {k for k in primary if k == "sim-0" or not k.startswith("sim-")}
    base = load(grid / "grid-layouts.json.gz")
    pd.DataFrame([provenance(root) for root in extra]).to_csv(out / "confirmation-jobs.csv", index=False)
    reference = None
    tables, work, witnesses = [], [], None
    for key, folder in sorted(extras.items()):
        raw = load(folder / f"{key}-confirm.json.gz")
        check_tape(folder, raw)
        if reference is None:
            check_layouts(dict(base, confirmation=raw["layouts"]))
            assert max(c["seed"] for c in base["test"]) < min(c["seed"] for c in raw["layouts"])
            assert [c["seed"] for c in raw["layouts"]] == sorted(c["seed"] for c in raw["layouts"])
            reference = raw["layouts"]
        assert raw["layouts"] == reference
        if witnesses is None:
            witnesses = raw["witnesses"]
        assert raw["witnesses"] == witnesses
        fits = [key] if key != "sim-0" else [f"sim-{i}" for i in range(5)]
        steps = sum(m["ticks"] for r in raw["records"] for m in r["metrics"].values())
        work.append(
            dict(
                fit=key,
                episodes=4 * CASES * PLANS,
                steps=steps,
                replay_steps=steps,
                model_steps=REPEAT
                * sum(
                    r["forecasts"] + sum(m["calls"] for m in r["metrics"].values())
                    for r in raw["records"]
                ),
                witness_episodes=len(raw["witnesses"]),
                witness_steps=sum(w["ticks"] for w in raw["witnesses"]),
                refit_steps=raw["fit"]["train"]["native"]
                + raw["fit"].get("validation", {}).get("native", 0),
            )
        )
        for fit in fits:
            lock = verify_fit(primary[fit], folder, raw, spec)
            tables.append(pd.DataFrame(rows(raw, lock)))
            print(fit, "matched lock, controls and forecasts", len(tables[-1]), flush=True)
    pd.DataFrame(work).to_csv(out / "confirmation-work.csv", index=False)
    df = pd.concat(tables, ignore_index=True)
    assert not df.duplicated(["mode", "seed", "case", "side", "placement", "rule", "method"]).any()
    transitions(df).to_csv(out / "confirmation-transitions.csv", index=False)
    df.to_csv(
        out / "confirmation-episodes.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    summary = interval(
        df,
        ["mode", "rule", "method"],
        [
            "safe",
            "goal",
            "violation",
            "cost",
            "severity",
            "ticks",
            "predicted_safe",
            "false_safe",
            "peak",
            "repair",
            "regression",
            "timeout",
            "changed_commands",
            "clearance_error",
            "peak_error",
            "trajectory_rmse",
        ],
    )
    summary.to_csv(out / "confirmation-summary.csv", index=False)
    if not partial:
        refs = []
        for k in ("cma-6-256", "fixed", "constrained"):
            sub = df[df.method.isin(["guarded", "cma-6-256"])]
            refs.append(
                interval(
                    sub,
                    ["mode", "rule", "method"],
                    ["safe", "goal", "violation", "cost", "ticks"],
                    df[df.method == k],
                ).assign(comparator=k)
            )
        pd.concat(refs).to_csv(out / "confirmation-guard.csv", index=False)
        paired, vs_zero = budget_contrasts(df)
        paired.to_csv(out / "confirmation-paired.csv", index=False)
        vs_zero.to_csv(out / "confirmation-vs-zero.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("--primary", type=Path, nargs="+", required=True)
    p.add_argument("--extra", type=Path, nargs="+", required=True)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    collect(a.grid, a.primary, a.extra, a.out, a.partial)
