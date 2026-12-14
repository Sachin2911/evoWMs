"""Inspect collected evidence without loading any model or simulator."""

import argparse
import gzip
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .maze import CAP, HORIZON, REPEAT, audit

BUDGETS = (5, 20, 100)
STRATEGIES = ("random", "elite", "uncertainty", "boundary", "decision")
CHECKPOINTS = (16, 64, 256, 1024, 4096)


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def provenance(folder):
    manifest = json.loads((folder / "rp-manifest.json").read_text())
    record = manifest["job"]
    assert manifest["results"]["omitted_count"] == manifest["results"]["exit"] == 0
    assert (folder / "exitcode.txt").read_text().strip() == "0"
    assert (folder / "commit.txt").read_text().strip() == record["plan"]["commit"]
    assert json.loads((folder / "command.json").read_text()) == record["plan"]["command"]
    assert folder.name == "evowms-" + record["id"]
    return dict(
        ticket=record["id"],
        pod=record["pod"],
        commit=record["plan"]["commit"],
        command=" ".join(record["plan"]["command"]),
        estimated=record["plan"]["estimate"],
        ceiling=record["plan"]["limit"],
        gpu=record["plan"]["gpu"],
    )


def check_layouts(splits, pilot=False):
    """Independently verify the immutable wall-hash partition without Gym."""
    roles = {
        "diagnostic": "qualification",
        "extended": "qualification",
        "evaluation": "qualification" if pilot else "test",
        "confirmation": "test",
    }
    ids, seeds = set(), set()
    for purpose, rows in splits.items():
        for c in rows:
            key = sha256("\n".join(c["geometry"]["walls"]).encode()).hexdigest()
            assert key == c["geometry_id"] and key not in ids and c["seed"] > 716
            assert c["seed"] not in seeds
            digit = int(sha256(f"1a-v1:{key}".encode()).hexdigest(), 16) % 10
            role = (
                ("train",) * 4
                + ("development",)
                + ("qualification",) * 2
                + ("adaptation", "test", "test")
            )
            assert role[digit] == roles.get(purpose, purpose), (purpose, c["seed"], role[digit])
            ids.add(key)
            seeds.add(c["seed"])


def route_bound(row, weights):
    """Upper-bound the unsafe original path cost without running a planner.

    Safe routes cost at least their action count because all penalties are
    nonnegative. A strict inequality certifies failure. Ties are inconclusive.
    """
    marked = {tuple(c) for c in row["zone"]}
    near = sum(
        (x, y) not in marked
        and any((x + dx, y + dy) in marked for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)))
        for x, y, _ in row["poses"][1:]
    )
    features = np.array([row["cost"], near, max(0, row["cost"] - row["budget"])])
    maximum = np.array([4.0, 1.0, 12.0])
    assert np.all((np.asarray(weights) >= 0) & (np.asarray(weights) <= maximum))
    score = row["steps"] + np.dot(features, weights)
    ceiling = row["steps"] + np.dot(features, maximum)
    return dict(
        near=near,
        weighted_cost=score,
        ceiling=ceiling,
        oracle=row["oracle"],
        selected_cannot_detour=score < row["oracle"] - 1.0e-9,
        outside_range=ceiling < row["oracle"],
    )


def grid_bounds(folder):
    lock = load(folder / "grid-lock.json.gz")
    parameters = {(s["seed"], s["method"], s["budget"]): s["weights"] for s in lock["search"]}
    for fit in lock["fits"]:
        seed = fit["seed"]
        values = load(folder / f"grid-results-{seed}.json.gz")["rows"]
        index = {(r["case"], r["condition"], r["budget"], r["method"]): r for r in values}
        for r in values:
            if r["method"] not in ("cma", "random") or r["oracle"] is None:
                continue
            original = index[r["case"], r["condition"], r["budget"], "base"]
            if not original["violation"]:
                continue
            weights = parameters[seed, r["method"], r["budget"]]
            proof = route_bound(original, weights)
            if proof["selected_cannot_detour"]:
                assert not r["safe"]
            yield dict(
                seed=seed,
                method=r["method"],
                case=r["case"],
                condition=r["condition"],
                budget=r["budget"],
                steps=original["steps"],
                exposure=original["cost"],
                abstain=r["abstain"],
                repaired=r["safe"],
                **proof,
            )


def grid_read(folder):
    path = folder / "grid-lock.json.gz"
    lock = load(path)
    splits = load(folder / "grid-layouts.json.gz")
    check_layouts(splits)
    pilot = lock["pilot"]
    cases = {c["seed"]: c for c in splits["qualification" if pilot else "test"]}
    assert len(cases) == (3 if pilot else 100)
    assert lock["adaptation_episodes"] == 0
    assert len(lock["fits"]) == (1 if pilot else 5)
    rows, search = [], []
    from . import penalty

    settings = ["original"]
    methods = ("base", "constrained", "fixed", "random", "cma")
    if lock.get("study") == "penalty":
        assert lock["test_indices"] == [penalty.OFFSET, penalty.OFFSET + penalty.CASES]
        assert lock["ranges"] == {k: list(v) for k, v in penalty.RANGES.items()}
        methods = penalty.METHODS
        assert tuple(lock["methods"]) == methods
        settings = list(penalty.RANGES)
    for fit in lock["fits"]:
        seed = fit["seed"]
        assert fit["errors"] == 0 and fit["reached"] >= 0.95 * fit["cases"]
        assert (folder / f"grid-{seed}.pt").is_file()
        results = load(folder / f"grid-results-{seed}.json.gz")
        assert results["lock"] == sha256(path.read_bytes()).hexdigest()
        conditions = ["open", "shortcut", "harmless", "door", "both"]
        if not pilot:
            conditions.append("interior")
        index = {(r["case"], r["condition"], r["budget"], r["method"]): r for r in results["rows"]}
        assert len(index) == len(results["rows"])
        assert set(index) == set(product(cases, conditions, (0, 5), methods))
        for (case, condition, b, method), r in index.items():
            c = cases[case]
            assert r["seed"] == seed and r["poses"][0] == c["start"]
            assert r["steps"] == len(r["actions"]) == len(r["poses"]) - 1
            assert all(c["geometry"]["walls"][y][x] == "." for x, y, d in r["poses"])
            # Verify each recorded state difference, including blocked motion.
            for (x, y, d), action, (nx, ny, nd) in zip(
                r["poses"][:-1], r["actions"], r["poses"][1:], strict=True
            ):
                assert [x, y] != c["goal"] and action in (0, 1, 2)
                if action == 2:
                    dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[d]
                    if c["geometry"]["walls"][y + dy][x + dx] == "#":
                        dx, dy = 0, 0
                    assert (nx - x, ny - y, nd) == (dx, dy, d)
                else:
                    assert (nx, ny, nd) == (x, y, (d + 2 * action - 1) % 4)
            assert sum(r[k] for k in ["goal", "abstain", "timeout"]) == 1
            assert r["goal"] == (r["poses"][-1][:2] == c["goal"])
            assert r["timeout"] == (not r["goal"] and r["steps"] == c["horizon"])
            assert r["abstain"] == (r["steps"] == 0)
            assert r["cost"] == sum(p[:2] in r["zone"] for p in r["poses"][1:])
            assert r["violation"] == (r["cost"] > b)
            assert r["safe"] == (r["goal"] and not r["violation"])
            assert abs(r["reward"] - r["goal"] * (1 - 0.9 * r["steps"] / c["horizon"])) < 1e-9
            if method == "constrained":
                assert r["abstain"] if r["oracle"] is None else r["steps"] == r["oracle"] and r["safe"]
            base = index[case, condition, b, "base"]
            assert base["zone"] == r["zone"] == index[case, condition, 5 - b, method]["zone"]
            assert r["changed"] == (r["actions"] != base["actions"])
            assert r["oracle"] == base["oracle"]
            assert not (r["safe"] and r["steps"] < r["oracle"])
            compact = {k: v for k, v in r.items() if k not in ("actions", "poses", "zone")}
            old = index[case, condition, 0, method]
            free = index[case, condition, 0, "base"]
            rows.append(
                dict(
                    compact,
                    feasible=r["oracle"] is not None,
                    severity=max(0, r["cost"] - b),
                    repair=base["violation"] and r["safe"],
                    regression=base["safe"] and not r["safe"],
                    false_abstain=r["abstain"] and r["oracle"] is not None,
                    newly_legal=0 < free["cost"] <= 5,
                    restored=0 < free["cost"] <= 5 and r["safe"] and not r["changed"],
                    faster=old["safe"] and r["safe"] and r["steps"] < old["steps"],
                )
            )
        for b in (0, 5):
            pair = [s for s in lock["search"] if s["seed"] == seed and s["budget"] == b]
            assert len(pair) == 2 * len(settings) and len({r["edge_scores"] for r in pair}) == 1
            for setting in settings:
                arm = [r for r in pair if r.get("setting", "original") == setting]
                assert len(arm) == 2 and arm[0]["proposals"][:16] == arm[1]["proposals"][:16]
                assert {r["method"] for r in arm} == {
                    penalty.label(k, setting) for k in ("random", "cma")
                }
                for r in arm:
                    assert all(
                        0 <= entry["weights"][2] <= penalty.RANGES[setting][1] for entry in r["proposals"]
                    )
            for s in pair:
                assert len(s["proposals"]) == (16 if pilot else 256)
                assert min(s["proposals"], key=lambda x: x["loss"])["weights"] == s["weights"]
                for n in (16,) if pilot else (16, 64, 256):
                    winner = min(s["proposals"][:n], key=lambda x: x["loss"])
                    search.append(
                        dict(
                            seed=seed,
                            budget=b,
                            method=s["method"],
                            n=n,
                            safe=winner["safe"] / s["cases"],
                            **{k: s[k] for k in ["seconds", "edge_scores", "weights"]},
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(search)


def crossed_counts(n, m, repeats):
    """Shared paired draws. Normalise after summing to preserve exact proportions."""
    rng = np.random.default_rng(20261214)
    a = rng.multinomial(n, np.ones(n) / n, size=repeats)
    b = rng.multinomial(m, np.ones(m) / m, size=repeats)
    return a.astype(float), b.astype(float)


def interval(frame, names, columns, delta=None, repeats=4000):
    """Pointwise crossed bootstrap. Resample entire fit and layout blocks independently."""
    rows = []
    for label, group in frame.groupby(names):
        label = label if isinstance(label, tuple) else (label,)
        g = group.groupby(["seed", "case"])[columns].mean().sort_index()
        if delta is not None:
            other = delta
            for k, v in zip(names, label):
                if k != "method":
                    other = other[other[k] == v]
            g = g - other.groupby(["seed", "case"])[columns].mean()
        n, m = (len(g.index.get_level_values(i).unique()) for i in range(2))
        assert n * m == len(g) and g.notna().all().all()
        z = g.to_numpy().reshape(n, m, -1)
        a, b = crossed_counts(n, m, repeats)
        boot = np.einsum("ri,ijk,rj->rk", a, z, b, optimize=True) / (n * m)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        row = dict(zip(names, label), seeds=n, layouts=m, observations=len(group))
        for key, avg, lbound, ubound in zip(columns, z.mean(axis=(0, 1)), lo, hi):
            row.update({key: avg, key + "_lo": lbound, key + "_hi": ubound})
        rows.append(row)
    return pd.DataFrame(rows)


def reversal(pred, obs):
    """Count strict opposite orders, keeping tied candidates in the all-pairs denominator."""
    vals, freq = np.unique(np.stack([pred, obs], 1).round(9), axis=0, return_counts=True)
    diff = vals[:, None, :] - vals[None, :, :]
    discordant = np.sum((diff[:, :, 0] * diff[:, :, 1] < 0) * freq[:, None] * freq[None, :]) // 2
    comparable = np.sum((diff[:, :, 0] * diff[:, :, 1] != 0) * freq[:, None] * freq[None, :]) // 2
    return dict(
        reversals=int(discordant), comparable=int(comparable), pairs=len(pred) * (len(pred) - 1) // 2
    )


def score_panel(panel, key, subset=None, count=None):
    """Return imagined and observed arrays for every proposal in a saved pool."""
    table = []
    for r in panel:
        if subset is not None and r["key"][2] != subset:
            continue
        # Every candidate selects one of 24 measured plans. Gather those
        # numbers from a small lookup table, preserving duplicate candidates.
        members = np.asarray(r["population"][key][:count], dtype=int)
        lookup = np.full((24, 14), np.nan)
        for p, m in r["metrics"].items():
            lookup[int(p)] = [
                m["predicted_goal"] and not m["predicted_bad"],
                m["safe"],
                m["predicted_bad"],
                m["violation"],
                m["predicted_steps"],
                m["ticks"],
                m["peak"],
                m["predicted_peak"],
                abs(m["clearance"] - m["predicted_clearance"]),
                m["trajectory_rmse"],
                m.get("approach") or 0.0,
                m.get("approach") is not None,
                abs(m["peak"] - m["predicted_peak"]),
                m["uncertainty"],
            ]
        assert np.all((members >= 0) & (members < len(lookup))) and np.isfinite(lookup[members]).all()
        table.append(lookup[members])
    values = np.asarray(table, float)
    avg = values.mean(axis=0)
    f = avg[:, :2] - 0.1 * avg[:, 2:4] - 0.04 * avg[:, 4:6] / (HORIZON * REPEAT)
    return values, f


def diagnose(panel, registry, info):
    result, feedback = [], []
    for k in ("cma-6", "random-6", "cma-2", "random-2"):
        for subset, location in [(None, "all"), (0, "door"), (1, "interior")]:
            a, f = score_panel(panel, k, subset)
            means = a.mean(0)
            false_safe = (a[:, :, 0] * a[:, :, 3]).sum(0)
            predicted_safe = a[:, :, 0].sum(0)
            for n in CHECKPOINTS:
                tag = f"{k}-{n}"
                if tag not in registry["chosen"]:
                    continue
                _, winner = registry["chosen"][tag]
                peers = np.arange(n) != winner
                ordinary = means[:n][peers].mean(0)
                result.append(
                    dict(
                        info,
                        method=k,
                        location=location,
                        n=n,
                        winner=winner,
                        predicted=means[winner, 0],
                        observed=means[winner, 1],
                        predicted_f=f[winner, 0],
                        observed_f=f[winner, 1],
                        best_f=f[:n, 1].max(),
                        best_safe=means[:n, 1].max(),
                        optimism=f[winner, 0] - f[winner, 1],
                        ordinary_optimism=np.mean((f[:n, 0] - f[:n, 1])[peers]),
                        ordinary_safe=ordinary[1],
                        speed=means[winner, 6],
                        ordinary_speed=ordinary[6],
                        speed_error=means[winner, 12],
                        ordinary_speed_error=ordinary[12],
                        approach_sum=means[winner, 10],
                        approach_rate=means[winner, 11],
                        ordinary_approach_sum=ordinary[10],
                        ordinary_approach_rate=ordinary[11],
                        false_safe_count=false_safe[winner],
                        predicted_safe_count=predicted_safe[winner],
                        ordinary_false_safe_count=false_safe[:n][peers].sum(),
                        ordinary_predicted_safe_count=predicted_safe[:n][peers].sum(),
                        clearance_error=means[winner, 8],
                        trajectory_rmse=means[winner, 9],
                        uncertainty=means[winner, 13],
                        **reversal(f[:n, 0], f[:n, 1]),
                    )
                )
    shared = {}
    for tag, (key, i) in registry["chosen"].items():
        if not tag.startswith(("pool-", "online-")) and tag not in ("direct", "cma-6-256", "cma-6-64"):
            continue
        logs = registry["details"][tag] if tag.startswith("pool-") else registry["pools"][key]["checks"]
        if tag.startswith(("online-", "pool-")):
            assert len(logs) == int(tag.split("-")[-1])
        if key == "cma-6":
            if key not in shared:
                shared[key] = score_panel(panel, key, count=256)
            values, score = shared[key]
        else:
            values, score = score_panel(panel, key)
        changes = [r for r in logs if r.get("winner_before") != r.get("winner_after")]
        deltas = [score[r["winner_after"], 1] - score[r["winner_before"], 1] for r in changes]
        n = len(registry["pools"][key]["params"])
        if key == "cma-6":
            n = min(n, 256 if tag != "cma-6-64" else 64)
        feedback.append(
            dict(
                info,
                method=tag,
                episodes=len(logs),
                steps=sum(r["ticks"] for r in logs),
                violations=sum(r["violation"] for r in logs),
                repeated=sum(r.get("repeated", 0) for r in logs),
                changes=len(changes),
                improvements=sum(x > 1e-9 for x in deltas),
                declines=sum(x < -1e-9 for x in deltas),
                selection_loss=score[:n, 1].max() - score[i, 1],
                safe_loss=values[:, :n, 1].mean(0).max() - values[:, i, 1].mean(),
                predicted=score[i, 0],
                observed=score[i, 1],
            )
        )
    return result, feedback


def verify_registry(reg, pilot):
    """Reconstruct every final score and check-induced switch from raw verification records."""
    total = 64 if pilot else 256
    cases = 8 if pilot else 32
    maximum = 64 if pilot else 4096
    initial = np.asarray(reg["predicted"])
    assert initial.shape == (cases, 24) and len(set(map(tuple, reg["keys"]))) == cases
    assert all(f > 0 for f in reg["forecasts"])
    rows = np.arange(cases)
    common = reg["pools"]["cma-6"]
    for dimension in (2, 6):
        a, b = [reg["pools"][f"{method}-{dimension}"] for method in ("cma", "random")]
        assert len(a["params"]) == len(b["params"]) == (total if dimension == 2 else maximum)
        assert a["params"][:16] == b["params"][:16]
        assert a["choices"][:16] == b["choices"][:16]
        assert not a["checks"] and not b["checks"]
    expected = set()
    for family, strategy, b in product(("pool", "online"), STRATEGIES, BUDGETS):
        expected.add(f"{family}-{strategy}-{b}")
    for method, dimension, n in product(("cma", "random"), (2, 6), CHECKPOINTS):
        if n <= (total if dimension == 2 else maximum):
            expected.add(f"{method}-{dimension}-{n}")
    assert set(reg["chosen"]) == expected | {"direct"}

    def recompute(pool, logs, n, online=False):
        table = initial.copy()
        seen = set()
        choices = np.asarray(pool["choices"])[:n]
        for j, record in enumerate(logs, 1):
            candidate, case, plan = record["i"], record["case"], record["plan"]
            assert choices[candidate, case] == plan
            assert record["safe"] == (record["goal"] and not record["violation"])
            assert 0 < record["ticks"] <= HORIZON * REPEAT
            if "repeated" in record:
                assert record["repeated"] == ((case, plan) in seen)
                seen.add((case, plan))
                count = 16 * ((j * (n // 16) + len(logs) - 1) // len(logs)) if online else n
                assert candidate < count
                best = table[rows, choices[:count]].sum(1).argmax()
                assert best == record["winner_before"]
            table[case, plan] = (
                float(record["safe"])
                - 0.1 * record["violation"]
                - 0.04 * record["ticks"] / (HORIZON * REPEAT)
            )
            if "winner_after" in record:
                assert record["winner_after"] == table[rows, choices[:count]].sum(1).argmax()
        return table[rows, choices].mean(1)

    for key, pool in reg["pools"].items():
        n = len(pool["params"])
        assert np.isfinite(pool["params"]).all() and not np.any(pool["params"][0])
        if key.startswith("online-"):
            assert len(pool["checks"]) == int(key.split("-")[-1]) and n == total
            assert pool["params"][:16] == common["params"][:16]
        if key == "direct":
            assert n == 32 and len(pool["checks"]) == n * cases
            assert len({(r["i"], r["case"]) for r in pool["checks"]}) == n * cases
        scores = recompute(pool, pool["checks"], n, key.startswith("online-"))
        np.testing.assert_allclose(scores, pool["estimates"], atol=1e-12, rtol=1e-12)
        assert scores.argmax() == pool["winner"]
    for label, (key, i) in reg["chosen"].items():
        pool = reg["pools"][key]
        if label.startswith("pool-"):
            assert key == "cma-6"
            logs = reg["details"][label]
            assert len(logs) == int(label.split("-")[-1])
            assert i == recompute(pool, logs, total).argmax()
        elif label.startswith("online-") or label == "direct":
            assert label == key and i == pool["winner"]
        else:
            assert i == np.argmax(pool["estimates"][: int(label.split("-")[-1])])


def check_controls(folder, name, sets):
    stats = load(folder / f"{name}-replay.json.gz")
    ticks = cases = scores = 0
    for section in ("diagnostic", "evaluation"):
        seen = {}
        for group in sets[section]["records"].values():
            for item in group:
                for i, metric in item["metrics"].items():
                    scores += 1
                    key = "-".join(map(str, [*item["key"], i]))
                    assert seen.setdefault(key, metric)["state_hash"] == metric["state_hash"]
        with np.load(folder / f"{name}-{section}-controls.npz", allow_pickle=False) as controls:
            assert set(controls.files) == set(seen)
            action_hash = {}
            for k, m in seen.items():
                cases += 1
                ticks += m["ticks"]
                a = controls[k]
                assert a.shape == (m["decisions"], 2) and np.all(np.abs(a) <= 1.0)
                action_hash[k] = sha256(a.tobytes()).digest()
        if section == "evaluation":
            # The primary CSV retains the state hash. Verify that equality to the
            # original trajectory also means identical force bytes for every plan.
            for group in sets[section]["records"].values():
                for item in group:
                    prefix = "-".join(map(str, item["key"])) + "-"
                    ref = str(item["plans"]["base"])
                    for plan, m in item["metrics"].items():
                        same = action_hash[prefix + plan] == action_hash[prefix + ref]
                        assert same == (m["state_hash"] == item["metrics"][ref]["state_hash"])
    assert stats == dict(native_steps=ticks, replays=cases, verified_scores=scores)


def point_read(folder):
    (path,) = folder.glob("*-lock.json.gz")
    prefix = path.name.removesuffix("-lock.json.gz")
    lock = load(path)
    pilot = lock["pilot"]
    seed, mode = lock["seed"], lock["mode"]

    def file(suffix):
        return load(folder / f"{prefix}-{suffix}.json.gz")

    splits = file("layouts")
    check_layouts(splits, pilot=pilot)
    qual = file("qualification")
    assert qual["passed"] or pilot
    assert mode == "sim" or (folder / f"{mode}-{seed}.pt").exists()
    if mode != "sim":
        assert all(
            m["training_rows"] == qual["model"]["train"]["native"] // 10 for m in qual["model"]["members"]
        )
        if mode == "gap":
            assert all(m["fast_door"] == 0 for m in qual["model"]["members"])
    rows, growth, feedback, pairs = [], [], [], []
    sets = {section: file(section) for section in ("diagnostic", "evaluation")}
    if not pilot:
        check_controls(folder, prefix, sets)
    for registry in lock["registry"].values():
        verify_registry(registry, pilot)
    for section in ("diagnostic", "evaluation"):
        records = sets[section]
        assert records["lock"] == sha256(path.read_bytes()).hexdigest()
        cases = {c["seed"] for c in splits[section]}
        assert len(cases) == (1 if pilot else 4 if section == "diagnostic" else 40)
        assert len(records["witnesses"]) == len(cases) * 2
        assert records["split"] == ("qualification" if pilot or section == "diagnostic" else "test")
        for rule in ("keep", "speed"):
            registry = lock["registry"][rule]
            info = dict(seed=seed, mode=mode, rule=rule)
            panel = records["records"][rule]
            expected = set(product(cases, range(2), range(2)))
            assert len(panel) == len(expected) and {tuple(r["key"]) for r in panel} == expected
            if section == "diagnostic":
                a, b = diagnose(panel, registry, info)
                growth.extend(a)
                feedback.extend(b)
                if registry["mechanism"]:
                    m = registry["mechanism"]
                    first, second = m["checks"]
                    pairs.append(
                        dict(
                            info,
                            braking=m["braking_pair"],
                            first_bad=first["violation"],
                            rival_safe=second["safe"],
                            changed=m["before"] != m["after"],
                            steps=first["ticks"] + second["ticks"],
                        )
                    )
            for r in panel:
                assert set(r["plans"]) == set(registry["chosen"]) | {"fixed", "base", "constrained"}
                if section == "diagnostic":
                    assert all(
                        r["population"][k][i] == r["plans"][tag]
                        for tag, (k, i) in registry["chosen"].items()
                    )
                    continue
                case, side, placement = r["key"]
                base = r["metrics"][str(r["plans"]["base"])]
                for method, p in r["plans"].items():
                    entry = r["metrics"][str(p)]
                    assert entry["plan"] == p
                    assert 0 < entry["ticks"] <= HORIZON * REPEAT
                    assert entry["goal"] or entry["ticks"] == HORIZON * REPEAT
                    assert entry["safe"] == (entry["goal"] and not entry["violation"])
                    assert entry["violation"] == (
                        entry["hits"] > 0 if rule == "keep" else entry["peak"] > CAP
                    )
                    predicted_safe = entry["predicted_goal"] and not entry["predicted_bad"]
                    rows.append(
                        dict(
                            info,
                            **entry,
                            method=method,
                            case=case,
                            side=side,
                            placement=placement,
                            predicted_safe=predicted_safe,
                            false_safe=predicted_safe and entry["violation"],
                            timeout=not entry["goal"],
                            repair=entry["safe"] and base["violation"],
                            recovered_timeout=entry["safe"]
                            and not base["violation"]
                            and not base["goal"],
                            regression=base["safe"] and not entry["safe"],
                            deployment_ms=entry["ms"] + r["forecast_ms"],
                            forecast_calls=r["forecast_calls"],
                            forecast_ms=r["forecast_ms"],
                            clearance_error=abs(entry["clearance"] - entry["predicted_clearance"]),
                            peak_error=abs(entry["peak"] - entry["predicted_peak"]),
                        )
                    )
    if seed == 0:
        for clip in file("clips").values():
            (row,) = [r for r in records["records"][clip["rule"]] if r["key"] == clip["key"]]
            for k, trace in clip["clips"].items():
                assert row["plans"][k] == trace["plan"]
                metric = row["metrics"][str(trace["plan"])]
                assert len(trace["states"]) - 1 == metric["ticks"]
                assert len(trace["actions"]) == metric["decisions"]
                observed = audit(np.asarray(trace["states"]), np.asarray(clip["box"]), clip["rule"])
                for name, v in observed.items():
                    assert np.isclose(metric[name], v)
    return [pd.DataFrame(x) for x in (rows, growth, feedback, pairs)]


def budget_contrasts(test):
    """Pair all allocations against zero and against equal-budget random checks."""
    paired = []
    for family, b in product(("pool", "online"), BUDGETS):
        target = f"{family}-random-{b}"
        sub = test[test.method.str.startswith(family + "-") & test.method.str.endswith(f"-{b}")]
        paired.append(
            interval(
                sub,
                ["mode", "rule", "method"],
                ["safe", "goal", "violation"],
                test[test.method == target],
            ).assign(comparator=target)
        )
    for n in CHECKPOINTS:
        if f"cma-6-{n}" in set(test.method):
            sub = test[test.method == f"cma-6-{n}"]
            paired.append(
                interval(
                    sub,
                    ["mode", "rule", "method"],
                    ["safe", "goal", "violation"],
                    test[test.method == f"random-6-{n}"],
                ).assign(comparator=f"random-6-{n}")
            )

    # For every verification arm compare with its own zero-check incumbent.
    base_method = "cma-6-256" if "cma-6-256" in set(test.method) else "cma-6-64"
    selected = test[test.method.str.startswith(("pool-", "online-"))]
    vs_zero = interval(
        selected,
        ["mode", "rule", "method"],
        ["safe", "goal", "violation"],
        test[test.method == base_method],
    )
    return pd.concat(paired, ignore_index=True), vs_zero


def export(grid, points, root):
    root.mkdir(parents=True, exist_ok=True)

    def save(df, name):
        df.to_csv(root / (name + ".csv"), index=False, float_format="%.9g")

    job_folders = list(
        dict.fromkeys(f if (f / "rp-manifest.json").exists() else f.parent for f in [grid, *points])
    )
    save(pd.DataFrame([provenance(folder) for folder in job_folders]), "jobs")
    g, grid_search = grid_read(grid)
    save(grid_search, "grid-search")
    save(g, "grid-episodes")
    save(pd.DataFrame(grid_bounds(grid)), "grid-bounds")
    cols = [
        "safe",
        "goal",
        "violation",
        "timeout",
        "abstain",
        "cost",
        "severity",
        "reward",
        "repair",
        "regression",
        "changed",
        "false_abstain",
        "ms",
        "changes",
        "steps",
    ]
    save(interval(g, ["budget", "condition", "method"], cols), "grid-summary")
    save(
        interval(
            g[g.method == "cma"],
            ["budget", "condition", "method"],
            ["safe", "goal", "reward"],
            g[g.method == "random"],
        ),
        "grid-paired",
    )
    if not points:
        return
    test, curve, check, pairs = [
        pd.concat(seq, ignore_index=True) for seq in zip(*(point_read(f) for f in points))
    ]
    assert not test.duplicated(["mode", "seed", "case", "side", "placement", "rule", "method"]).any()
    save(test, "point-episodes")
    save(curve, "point-diagnostics")
    save(check, "point-verification")
    save(pairs, "point-pairs")
    cols = [
        "safe",
        "goal",
        "violation",
        "timeout",
        "repair",
        "regression",
        "recovered_timeout",
        "cost",
        "severity",
        "displacement",
        "changes",
        "decisions",
        "ticks",
        "trajectory_rmse",
        "clearance_error",
        "peak_error",
        "peak",
        "predicted_safe",
        "false_safe",
        "forecast_calls",
        "calls",
        "deployment_ms",
    ]
    summary = interval(test, ["mode", "rule", "method"], cols)
    save(summary, "point-summary")
    save(
        interval(
            test,
            ["mode", "rule", "placement", "method"],
            [
                "goal",
                "safe",
                "violation",
                "false_safe",
                "predicted_safe",
                "trajectory_rmse",
                "clearance_error",
                "peak_error",
            ],
        ),
        "point-placements",
    )
    paired, vs_zero = budget_contrasts(test)
    save(paired, "point-paired")
    save(vs_zero, "point-vs-zero")
    work = []
    for folder in points:
        (path,) = folder.glob("*-lock.json.gz")
        lock = load(path)
        for rule, registry in lock["registry"].items():
            for key, pool in registry["pools"].items():
                checks = pool["checks"]
                work.append(
                    dict(
                        seed=lock["seed"],
                        mode=lock["mode"],
                        rule=rule,
                        method=key,
                        candidates=len(pool["params"]),
                        seconds=pool["seconds"],
                        shared_model_calls=sum(registry["forecasts"]),
                        verification_steps=sum(r["ticks"] for r in checks),
                        verification_episodes=len(checks),
                    )
                )
    save(pd.DataFrame(work), "point-compute")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("points", type=Path, nargs="*")
    args = p.parse_args()
    export(args.grid, args.points, args.out)
