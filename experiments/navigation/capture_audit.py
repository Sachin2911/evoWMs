"""Link each recovered trajectory to its pre-existing trial and action tape."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import load, provenance
from .confirm import tensor_digest
from .maze import REPEAT, audit


def run(grid, follow, capture, analysis):
    ticket = provenance(capture)
    assert "run.sh capture" in ticket["command"]
    clips = load(capture / "captures.json.gz")
    first = load(grid / "grid-layouts.json.gz")["test"][0]
    assert first == clips["native"]["case"]
    with np.load(capture / "native.npz", allow_pickle=False) as z:
        assert sorted(z.files) == clips["native"]["views"]
        assert "minigrid" in z.files
        for name in z.files:
            assert z[name].shape == (760, 760, 3) and z[name].dtype == np.uint8 and z[name].std() > 2
    source = load(follow / "broad-0-confirm.json.gz")
    assert (
        clips["weights"] == tensor_digest(follow / "broad-0.pt") == tensor_digest(capture / "broad-0.pt")
    )
    layouts = {c["seed"]: c for c in source["layouts"]}
    scores = {tuple(r["key"]): r for r in source["records"]}
    columns = ["mode", "seed", "rule", "case", "side", "placement", "method", "plan", "violation", "safe"]
    original = pd.read_csv(analysis / "confirmation-episodes.csv.gz", usecols=columns)
    sample = original[(original["mode"] == "broad") & (original.seed == 0) & (original.rule == "speed")]
    index = ["case", "side", "placement"]
    ranked = sample[(sample.method == "constrained") & sample.violation].sort_values(index)
    earliest = ranked.drop_duplicates("placement")
    assert {tuple(e["key"]) for e in clips["examples"]} == set(
        earliest[index].itertuples(index=False, name=None)
    )
    selected = sample.set_index(index + ["method"])
    results = []
    for e in clips["examples"]:
        unit = tuple(e["key"])
        ref = scores[unit]
        assert ref["box"] == e["box"] and layouts[unit[0]] == e["case"]
        assert e["forecasts"] == ref["forecasts"]
        assert set(e["clips"]) == {"constrained", "guarded"}
        for key, film in e["clips"].items():
            m = ref["metrics"][str(film["plan"])]
            assert m == film["metrics"]
            prior = selected.loc[(*unit, key)]
            assert prior.plan == film["plan"]
            states = np.asarray(film["states"], dtype=np.float64)
            predicted = np.asarray(film["prediction"], dtype=np.float64)
            assert states.shape == (m["ticks"] + 1, 4) and predicted.shape == (
                m["predicted_steps"] + 1,
                4,
            )
            assert sha256(states.tobytes()).hexdigest() == m["states"]
            for trajectory, name in [(states, ""), (predicted, "predicted_")]:
                checked = audit(trajectory, np.asarray(e["box"]), "speed")
                assert abs(checked["clearance"] - m[name + "clearance"]) < 1e-10
                assert abs(checked["peak"] - m[name + "peak"]) < 1e-10
                if not name:
                    assert checked["violation"] == prior.violation
            results.append(
                dict(
                    zip(index, unit),
                    ticket=ticket["ticket"],
                    method=key,
                    plan=film["plan"],
                    **m,
                    replay_steps=m["ticks"],
                    bank_steps=REPEAT * e["forecasts"] if key == "constrained" else 0,
                    execution_model_steps=REPEAT * m["calls"],
                )
            )
    table = pd.DataFrame(results)
    assert len(table) == 4 and table.placement.nunique() == 2
    table.to_csv(analysis / "capture.csv", index=False)
    print("Checked all four visual replays against original state hashes, selectors and forecasts.")
    print(table[["ticks", "bank_steps", "execution_model_steps"]].sum())


def restore(folder, stem, meta):
    """Reverse the frame-to-frame XOR encoding and verify the uncompressed bytes."""
    with np.load(folder / (stem + ".npz"), allow_pickle=False) as raw:
        data = raw["delta"]
    assert data.dtype == np.uint8 and data.shape == (meta["frames"], 608, 608, 3)
    np.bitwise_xor.accumulate(data, axis=0, out=data)
    assert sha256(data.tobytes()).hexdigest() == meta["digest"]
    return data


def scenes(grid, first_fit, folder, analysis):
    job = provenance(folder)
    records = load(folder / "scenes.json.gz")
    assert records["case"] == load(grid / "grid-layouts.json.gz")["test"][0]
    case = records["case"]["seed"]
    tape = load(first_fit / "broad-0-clips.json.gz")["speed-repair"]
    assert (
        records["point"]["weights"]
        == tensor_digest(first_fit / "broad-0.pt")
        == tensor_digest(folder / "broad-0.pt")
    )
    assert tape["case"] == case and records["point"]["key"] == tape["key"]
    assert tape["box"] == records["point"]["box"]
    grid_by_method = {
        r["method"]: r
        for r in load(grid / "grid-results-0.json.gz")["rows"]
        if r["case"] == case and r["condition"] == "shortcut" and r["budget"] == 0
    }
    work = []
    for name, ref, selector in [("original", "base", "base"), ("adapted", "cma", "cma-6-256")]:
        row = grid_by_method[ref]
        view = records["grid"]["views"][name]
        assert view["actions"] == row["actions"] and view["poses"] == row["poses"]
        assert view["frames"] == len(row["poses"]) and records["grid"]["zone"] == row["zone"]
        restore(folder, "grid-" + name, view)
        source = tape["clips"][selector]
        track = records["point"]["trajectories"][name]
        m = track["metrics"]
        assert track["plan"] == source["plan"]
        assert sha256(np.array(source["states"]).tobytes()).hexdigest() == m["states"]
        assert sha256(np.array(track["states"]).tobytes()).hexdigest() == m["states"]
        assert sha256(np.array(source["actions"]).tobytes()).hexdigest() == m["actions"]
        if records["camera"]:
            meta = records["camera"][name]
            assert meta["frames"] == len(records["ticks"])
            restore(folder, "point-" + name, meta)
        work.append(
            dict(
                ticket=job["ticket"],
                case=case,
                arm=name,
                grid_actions=row["steps"],
                grid_label_calls=records["grid"]["label_steps"] if ref == "base" else 0,
                point_ticks=m["ticks"],
                point_replay_ticks=m["ticks"],
                fit_ticks=sum(records["point"]["fit"][k]["native"] for k in ("train", "validation"))
                if ref == "base"
                else 0,
                forecast_ticks=REPEAT * records["point"]["forecasts"] if ref == "base" else 0,
                controller_ticks=REPEAT * m["calls"],
                peak=m["peak"],
                state_hash=m["states"],
                native_camera=bool(records["camera"]),
            )
        )
    pd.DataFrame(work).to_csv(analysis / "scenes.csv", index=False)
    print("The four camera replays agree with the original trajectories for layout", case)


if __name__ == "__main__":
    cli = ArgumentParser()
    for name in ("grid", "follow", "capture", "analysis"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    run(a.grid, a.follow, a.capture, a.analysis)
