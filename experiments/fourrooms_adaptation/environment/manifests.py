"""Assign entire wall layouts before selecting endpoints or inspecting routes."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from .world import Case, place_task, sample_geometry


def split_for(geometry_id: str) -> str:
    # Fixed assignment across all calls, even when the sample counts change.
    bucket = int(sha256(f"1a-v1:{geometry_id}".encode()).hexdigest(), 16) % 10
    return ("train", "train", "train", "train", "development",
            "qualification", "qualification", "adaptation", "test", "test")[bucket]


def generate(counts: dict[str, int], *, max_seeds: int = 25000) -> dict[str, list[Case]]:
    valid = {"train", "development", "qualification", "adaptation", "test"}
    if not counts or counts.keys() - valid or any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("request positive counts for known splits")
    splits = {name: [] for name in counts}
    seen = set()
    remaining = sum(counts.values())
    for seed in range(max_seeds):
        geometry = sample_geometry(seed)
        split = split_for(geometry.id)
        if geometry.id in seen or split not in counts or len(splits[split]) == counts[split]:
            continue
        seen.add(geometry.id)
        splits[split].append(place_task(seed, geometry, development=split == "development"))
        remaining -= 1
        if not remaining:
            return splits
    raise ValueError(f"insufficient distinct layouts after {max_seeds} seeds")


def save(path: Path, splits: dict[str, list[Case]]) -> str:
    """Never replace an existing manifest. Keep the returned digest with the run."""
    rows = {name: [case.record() for case in cases] for name, cases in splits.items()}
    data = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    with path.open("xb") as out:
        out.write(data)
    return sha256(data).hexdigest()


def load(path: Path, digest: str) -> dict[str, list[Case]]:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("manifest digest mismatch")
    seen = set()
    splits = {}
    for name, rows in json.loads(data).items():
        cases = []
        for row in rows:
            case = Case.from_record(row)
            key = case.geometry.id
            if key in seen or split_for(key) != name:
                raise ValueError("duplicate or misplaced geometry")
            if case != place_task(case.seed, case.geometry, development=name == "development"):
                raise ValueError("unexpected task assignment")
            seen.add(key)
            cases.append(case)
        splits[name] = cases
    return splits
