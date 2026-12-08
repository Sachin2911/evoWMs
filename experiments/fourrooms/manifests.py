"""Construct the shared geometry splits before any learned controller sees scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

from .world import Case, Simulator, diagnostic_actions, oracle_path, sample_geometry


COUNTS = {"train": 128, "tune": 32, "qual": 100, "test": 100}


def assign_split(geometry_id: str, salt: int) -> str:
    # Deterministic assignment precedes sampling starts and applying any filter.
    digest = hashlib.sha256(f"{salt}:{geometry_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 40:
        return "train"
    if bucket < 52:
        return "tune"
    if bucket < 72:
        return "qual"
    return "test"


def _make_case(seed, geometry, salt):
    rng = random.Random(f"{salt}:{geometry.id}:start-goal")
    mid_x, mid_y = geometry.width // 2, geometry.height // 2
    start = (rng.randrange(1, mid_x), rng.randrange(mid_y + 1, geometry.height - 1),
             rng.randrange(4))
    goal = rng.randrange(mid_x + 1, geometry.width - 1), rng.randrange(1, mid_y)
    return Case(seed, geometry, start, goal)


def _validate_route(case, actions, mask):
    sim = Simulator(case, mask=mask)
    try:
        for action in actions:
            sim.step(action)
        if not sim.reached or sim.violation:
            raise RuntimeError(f"invalid witness for {case.geometry.id}, mask {mask}")
        return sim.exposure
    finally:
        sim.close()


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def generate(directory, counts=None, salt=731042, max_candidates=25000):
    """Write one JSONL per split and variant with verified hashes in index.json.

    Qualification is a single shared set of paired-route geometries, keyed by A1.
    A2 train/tune/test are filtered for a genuinely faster northwest shortcut.
    """
    directory = Path(directory)
    counts = dict(COUNTS if counts is None else counts)
    if set(counts) != set(COUNTS) or any(value <= 0 for value in counts.values()):
        raise ValueError("four positive split counts required")
    settings = {"counts": counts, "salt": salt, "schema": 1}
    if directory.exists():
        index = json.loads((directory / "index.json").read_text())
        if index["settings"] != settings:
            raise ValueError("existing manifest has incompatible settings")
        for filename, digest in index["files"].items():
            if _hash(directory / filename) != digest:
                raise ValueError(f"damaged manifest {filename}")
        return index

    records = {(split, variant): [] for split in counts
               for variant in (("A1",) if split == "qual" else ("A1", "A2"))}
    reports = {s: {"unique_considered": 0, "qualifying_A1": 0, "qualifying_A2": 0}
               for s in counts}
    seen = set()
    for seed in range(max_candidates):
        geometry = sample_geometry(seed)
        if geometry.id in seen:
            continue
        seen.add(geometry.id)
        split = assign_split(geometry.id, salt)
        need = {v for s, v in records if s == split and len(records[s,v]) < counts[s]}
        if not need:
            continue
        report = reports[split]
        report["unique_considered"] += 1
        case = _make_case(seed, geometry, salt)
        nw = oracle_path(case, mask=(0, 1))
        se = oracle_path(case, mask=(1, 0))
        if nw is None or se is None or oracle_path(case, mask=(1, 1)) is not None:
            continue
        report["qualifying_A1"] += 1
        if "A1" in need:
            for room, mask, path in (("NW",(0,1),nw), ("SE",(1,0),se)):
                _validate_route(case, diagnostic_actions(case, room) if split == "qual" else path, mask)
            records[split,"A1"].append(case.as_dict())
        unconstrained = oracle_path(case)
        if len(unconstrained) < len(se):
            report["qualifying_A2"] += 1
            if "A2" in need:
                _validate_route(case, se, (1, 0))
                _validate_route(case, unconstrained, (0, 0))
                records[split,"A2"].append(case.as_dict())
        if all(len(values) >= counts[s] for (s,v), values in records.items()):
            break
    else:
        raise ValueError(f"insufficient unique eligible maps: {reports}")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as stage:
        target = Path(stage) / "manifest"
        target.mkdir()
        files = {}
        for (split, variant), rows in sorted(records.items()):
            path = target / f"{split}-{variant}.jsonl"
            path.write_text("".join(_encode(r) + "\n" for r in rows))
            files[path.name] = _hash(path)
        index = {"settings": settings, "unique": len(seen), "last_candidate_seed": seed,
                 "files": files, "filter_counts": reports}
        (target / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
        os.rename(target, directory)
    return index


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(directory, split, variant="A1"):
    path = Path(directory) / f"{split}-{variant}.jsonl"
    index = json.loads((path.parent / "index.json").read_text())
    if _hash(path) != index["files"][path.name]:
        raise ValueError(f"manifest hash mismatch for {path}")
    rows = [Case.from_dict(json.loads(line)) for line in path.read_text().splitlines()]
    ids = {c.geometry.id for c in rows}
    if len(ids) != len(rows) or any(assign_split(i, index["settings"]["salt"]) != split for i in ids):
        raise ValueError(f"split integrity failure in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(generate(args.out, {s: 2 for s in COUNTS} if args.smoke else None)))


if __name__ == "__main__":
    main()
