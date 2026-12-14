"""Validate fresh diagnostics against frozen primary populations and export contrasts."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .audit import diagnose, load, provenance, check_layouts
from .maze import CAP


def weights(path):
    """Compare tensor bytes from our own checkpoints, without unpickling."""
    with ZipFile(path) as archive:
        return {
            name.split("/", 1)[1]: sha256(archive.read(name)).digest()
            for name in archive.namelist()
            if "/data/" in name
        }


def join_feedback(records, reg, rule):
    """Map locked adapters to saved forecasts. No new planning or simulation."""
    from .control import Panel, PLANS
    from .search import Bank

    for start in range(0, len(records), 4):
        group = records[start : start + 4]
        tasks = []
        for record in group:
            raw = record["metrics"]
            assert len(raw) == PLANS
            features = [
                np.asarray([raw[str(j)][key] for j in range(PLANS)])
                for key in (
                    "predicted_goal",
                    "predicted_steps",
                    "predicted_clearance",
                    "predicted_peak",
                    "uncertainty",
                )
            ]
            tasks.append(SimpleNamespace(panel=Panel(*features, None, None, 0, 0.0)))
        bank = Bank(tasks, rule)
        for key, pool in reg["pools"].items():
            index = bank.choose(pool["params"])
            for j, record in enumerate(group):
                # Only selections made from the original registered vectors
                # enter analysis, even when a regenerated population agrees.
                record["population"][key] = index[:, j].copy()


def extend(folder, extra):
    (path,) = folder.glob("*-lock.json.gz")
    lock = load(path)
    mode, seed = lock["mode"], lock["seed"]
    name = f"{mode}-{seed}"
    primary = load(folder / f"{name}-diagnostic.json.gz")
    more = load(extra / f"{name}-supplement.json.gz")
    assert not lock["pilot"] and (more["mode"], more["seed"]) == (mode, seed)
    splits = load(folder / f"{name}-layouts.json.gz")
    check_layouts(dict(splits, extended=more["layouts"]))
    assert len({tuple(r["key"]) for r in more["records"]}) == len(more["records"]) == 80
    assert len(more["witnesses"]) == 40
    assert {r["key"][0] for r in more["records"]} == {c["seed"] for c in more["layouts"]}
    if mode != "sim":
        tensors = weights(folder / f"{name}.pt")
        assert tensors and tensors == weights(extra / f"{name}.pt"), f"different weights for {name}"
    with np.load(extra / f"{name}-supplement-controls.npz", allow_pickle=False) as data:
        assert len(data.files) == 24 * 80
        for r in more["records"]:
            for p, m in r["metrics"].items():
                z = data["-".join(map(str, [*r["key"], p]))]
                assert sha256(z.tobytes()).hexdigest() == m["actions"]
                assert z.shape == ((m["ticks"] + 9) // 10, 2) and np.all(np.abs(z) <= 1.0)
    results, feedback, comparison = [], [], []
    for rule, reg in lock["registry"].items():
        panel = primary["records"][rule].copy()
        for record in more["records"]:
            index = {}
            metrics = {}
            for plan, row in record["metrics"].items():
                bad = row["peak"] > CAP if rule == "speed" else row["hits"] > 0
                forecast = (
                    row["predicted_peak"] > CAP if rule == "speed" else row["predicted_clearance"] <= 0
                )
                metrics[plan] = dict(
                    row, safe=row["goal"] and not bad, violation=bad, predicted_bad=forecast
                )
            panel.append(dict(population=index, metrics=metrics, key=record["key"]))
        join_feedback(panel[-80:], reg, rule)
        for k, digest in more["hashes"][rule].items():
            original = reg["pools"][k]
            registered = sha256(
                np.array(original["params"], dtype=float).tobytes()
                + np.array(original["choices"], dtype=np.int64).tobytes()
            ).hexdigest()
            regenerated = np.stack(
                [
                    np.frombuffer(bytes.fromhex(r["members"][rule][k]), dtype=np.uint8)
                    for r in more["records"]
                ]
            )
            chosen = np.stack([r["population"][k] for r in panel[-80:]])
            assert regenerated.shape == chosen.shape
            diff = chosen != regenerated
            if digest == registered:
                assert not diff.any()
            comparison.append(
                dict(
                    fit=name,
                    rule=rule,
                    method=k,
                    registered=registered,
                    regenerated=digest,
                    identical=digest == registered,
                    changed=int(diff.sum()),
                    total=diff.size,
                    changed_first256=int(diff[:, :256].sum()),
                )
            )
        result, checks = diagnose(panel, reg, dict(seed=seed, mode=mode, rule=rule))
        results.extend(result)
        feedback.extend(checks)
    pairs = []
    data = more["checks"]
    for group, rows in [("controlled", data["controlled"]), ("in_pool", [data["in_pool"]])]:
        for trial in rows:
            if trial is None:
                continue
            a, b = trial["checks"]
            assert trial["key"][2] == 0
            assert a["plan"] // 12 == b["plan"] // 12 == trial["key"][1]
            assert a["brake"] != b["brake"]
            if group == "controlled":
                assert a["target"] == b["target"]
            if group == "in_pool":
                # Verify both replays and their effect against the locked pool.
                reg = lock["registry"]["speed"]
                original = reg["pools"]["cma-6"]
                plans = np.asarray(original["choices"][:256])
                estimates = np.asarray(original["estimates"][:256])
                corrected = np.asarray(reg["predicted"]).copy()
                reset = trial["reset"]
                assert reg["keys"][reset] == trial["key"]
                duo = trial["candidates"]
                for idx, m in zip(duo, trial["checks"], strict=True):
                    assert plans[idx, reset] == m["plan"]
                    assert corrected[reset, m["plan"]] == m["predicted"]
                    corrected[reset, m["plan"]] = m["observed"]
                after = corrected[np.arange(len(corrected)), plans].mean(1)
                assert (
                    trial["pool_before"] == estimates.argmax() and trial["pool_after"] == after.argmax()
                )
                assert (
                    trial["pair_before"] == estimates[duo].argmax()
                    and trial["pair_after"] == after[duo].argmax()
                )
            aa, bb = np.asarray(a["actions"]), np.asarray(b["actions"])
            n = min(len(aa), len(bb))
            different = np.flatnonzero(np.linalg.norm(aa[:n] - bb[:n], axis=1) > 1e-6)
            assert trial["first_distinct_action"] == (int(different[0]) if len(different) else None)
            first = trial["checks"][trial["before"]]
            rival = trial["checks"][1 - trial["before"]]
            pairs.append(
                dict(
                    mode=mode,
                    seed=seed,
                    group=group,
                    case=trial["key"][0],
                    side=trial["key"][1],
                    matched_speeds=trial.get("matched_speeds", True),
                    first_plan=first["plan"],
                    rival_plan=rival["plan"],
                    first_brake=first["brake"],
                    rival_brake=rival["brake"],
                    first_action=trial["first_distinct_action"],
                    first_bad=first["violation"],
                    rival_safe=rival["safe"],
                    rank_changed=trial["flip"],
                    candidates_changed=trial["pair_before"] != trial["pair_after"]
                    if group == "in_pool"
                    else None,
                    pool_changed=trial["pool_before"] != trial["pool_after"]
                    if group == "in_pool"
                    else None,
                    predicted=first["forecast_peak"],
                    executed=first["peak"],
                    rival_peak=rival["peak"],
                    different=trial["first_distinct_action"] is not None,
                    ticks=a["ticks"] + b["ticks"],
                    violations=int(a["violation"]) + int(b["violation"]),
                )
            )
    assert len(pairs) * 2 == data["budget"]
    return results, pairs, feedback, comparison


def main(out, primary, extra):
    metadata = [provenance(root) for root in extra]
    pd.DataFrame(metadata).to_csv(out / "supplement-jobs.csv", index=False)
    folders = {folder.name: folder for root in primary for folder in root.glob("*-[0-9]")}
    supplements = [folder for root in extra for folder in root.glob("*-[0-9]")]
    assert len(set(d.name for d in supplements)) == len(supplements)
    allrows, allpairs, feedback, comparison = [], [], [], []
    simulator = None
    for folder in sorted(supplements):
        if folder.name.startswith("sim-"):
            trace = load(folder / f"{folder.name}-supplement.json.gz")
            members = [(r["key"], r["metrics"]) for r in trace["records"]]
            if simulator is None:
                simulator = members
            assert simulator == members, "different simulator panel"
        rows, pairs, checks, identities = extend(folders[folder.name], folder)
        comparison.extend(identities)
        print(folder.name, "verified 24 diagnostic layouts and", len(pairs), "pairs", flush=True)
        allrows.extend(rows)
        allpairs.extend(pairs)
        feedback.extend(checks)
    pd.DataFrame(comparison).to_csv(out / "population-identity.csv", index=False)
    pd.DataFrame(allrows).to_csv(out / "extended-diagnostics.csv", index=False)
    pd.DataFrame(allpairs).to_csv(out / "braking-pairs.csv", index=False)
    pd.DataFrame(feedback).to_csv(out / "extended-verification.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--primary", nargs="+", required=True, type=Path)
    parser.add_argument("--extra", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    main(args.out, args.primary, args.extra)
