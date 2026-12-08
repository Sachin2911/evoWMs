"""Categorical action-conditioned dynamics fitted from observed MiniGrid transitions."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .world import Simulator

DELTAS = ((1, 0), (0, 1), (-1, 0), (0, -1))
CLASSES = ("left", "right", "advance", "stay")
FEATURES = ("wall_ahead", "wall_right", "wall_behind", "wall_left",
            "action_left", "action_right", "action_forward")
SCHEMA = 1


def feature_code(geometry, pose, action):
    x, y, heading = pose
    patch = 0
    for i in range(4):
        dx, dy = DELTAS[(heading + i) % 4]
        patch |= int(geometry.blocked(x + dx, y + dy)) << i
    return 3 * patch + action


def decode_features():
    rows = []
    for patch in range(16):
        for action in range(3):
            rows.append([(patch >> i) & 1 for i in range(4)] +
                        [int(i == action) for i in range(3)])
    return torch.tensor(rows, dtype=torch.float32)


def move(pose, change):
    x, y, d = pose
    if change == 0:
        return (x, y, (d - 1) % 4)
    if change == 1:
        return (x, y, (d + 1) % 4)
    if change == 2:
        dx, dy = DELTAS[d]
        return (x + dx, y + dy, d)
    if change == 3:
        return pose
    raise ValueError(change)


def infer_target(before, after):
    for change in range(len(CLASSES)):
        if move(before, change) == after:
            return change
    raise ValueError(f"unsupported observed transition: {before} -> {after}")


class Dynamics:
    def __init__(self, network):
        self.network = network.eval()
        # There are exactly 48 possible inputs. Batch the frozen predictions
        # once and preserve identical argmax semantics at each simulated step.
        with torch.inference_mode():
            self.choices = self.network(decode_features()).argmax(dim=1).tolist()

    def successor(self, geometry, pose, action):
        return move(pose, self.choices[feature_code(geometry, pose, action)])


def network():
    return nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 32),
                         nn.ReLU(), nn.Linear(32, 4))


def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["schema"] != SCHEMA or data["classes"] != list(CLASSES)
            or data["features"] != list(FEATURES)):
        raise ValueError("unexpected dynamics checkpoint schema")
    net = network()
    net.load_state_dict(data["weights"])
    return Dynamics(net)


def atomic_save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def geometry_fingerprint(cases):
    return hashlib.sha256(json.dumps([
        (c.geometry.id, c.start, c.goal, c.seed, c.horizon) for c in cases
    ], separators=(",", ":")).encode()).hexdigest()


def collect(cases, seed, samples=64):
    """Uniform poses plus deliberate doorway coverage. All labels come from step()."""
    counts = torch.zeros((48, 4), dtype=torch.int64)
    doorway_transitions = 0
    for case in cases:
        rng = np.random.default_rng(np.random.SeedSequence([seed, case.seed]))
        geom = case.geometry
        poses = [(x, y, d) for y, row in enumerate(geom.walls)
                 for x, cell in enumerate(row) if cell != "#" and (x, y) != case.goal
                 for d in range(4)]
        chosen = [poses[int(i)] for i in rng.choice(len(poses), min(samples, len(poses)), replace=False)]
        chosen.extend(p for p in poses if geom.room(*p[:2]) == "door")
        sim = Simulator(case)
        try:
            for pose in chosen:
                for action in range(3):
                    sim.reset(start=pose)
                    observed = sim.step(action).pose
                    target = infer_target(pose, observed)
                    counts[feature_code(geom, pose, action), target] += 1
                    if pose[:2] != observed[:2] and (
                        geom.room(*pose[:2]) == "door" or geom.room(*observed[:2]) == "door"
                    ):
                        doorway_transitions += 1
        finally:
            sim.close()
    if counts.sum() == 0 or doorway_transitions == 0 or not (counts.sum(0) > 0).all():
        raise ValueError("collection missing required dynamics coverage")
    return counts, doorway_transitions


def fit(train_cases, tune_cases, seed, output, epochs=400, patience=40):
    """Deterministic full-batch Adam on frequency-compressed cross-entropy."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    spec = {
        "seed": seed, "training": geometry_fingerprint(train_cases),
        "validation": geometry_fingerprint(tune_cases),
        "max_epochs": epochs, "patience": patience, "schema": SCHEMA
    }
    if {c.geometry.id for c in train_cases} & {c.geometry.id for c in tune_cases}:
        raise ValueError("training/validation geometry overlap")
    recovery = output / "dynamics.resume.pt"
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    best_loss, first_epoch, best_epoch, best_state = float("inf"), 0, -1, None
    if recovery.exists():
        saved = torch.load(recovery, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("stale dynamics recovery checkpoint")
        train, tune = saved["train"], saved["tune"]
        doorway_counts = saved["doorways"]
        net.load_state_dict(saved["current"])
        optimizer.load_state_dict(saved["optimizer"])
        best_state = saved["best"]
        best_epoch, best_loss = saved["best_epoch"], saved["best_loss"]
        first_epoch = epochs if saved["halted"] else saved["epoch"] + 1
    else:
        train, train_doors = collect(train_cases, seed)
        tune, tune_doors = collect(tune_cases, seed)
        doorway_counts = [train_doors, tune_doors]
    features = decode_features()
    for epoch in range(first_epoch, epochs):
        optimizer.zero_grad()
        loss = -(net(features).log_softmax(1) * train).sum() / train.sum()
        loss.backward()
        optimizer.step()
        with torch.inference_mode():
            valid = float(-(net(features).log_softmax(1) * tune).sum() / tune.sum())
        if valid < best_loss:
            best_loss, best_epoch = valid, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if (epoch + 1) % 25 == 0 or epoch + 1 == epochs or epoch - best_epoch >= patience:
            atomic_save(recovery, {
                "spec": spec, "train": train, "tune": tune, "doorways": doorway_counts,
                "epoch": epoch, "best_epoch": best_epoch, "best_loss": best_loss,
                "halted": epoch + 1 == epochs or epoch - best_epoch >= patience,
                "current": net.state_dict(), "optimizer": optimizer.state_dict(), "best": best_state
            })
        if epoch - best_epoch >= patience:
            break
    net.load_state_dict(best_state)
    model = Dynamics(net)
    confusion = torch.zeros(4, 4, dtype=torch.int64)
    for code, predicted in enumerate(model.choices):
        confusion[:, predicted] += tune[code]
    checkpoint = output / "dynamics.pt"
    atomic_save(checkpoint, {"schema": SCHEMA, "classes": list(CLASSES),
                             "features": list(FEATURES), "weights": best_state})
    if load_model(checkpoint).choices != model.choices:
        raise ValueError("reloaded checkpoint predictions differ")
    metrics = {**spec, "best_epoch": best_epoch, "validation_loss": best_loss,
               "train_transitions": int(train.sum()), "validation_transitions": int(tune.sum()),
               "doorway_transitions_train_validation": doorway_counts,
               "validation_confusion_true_by_pred": confusion.tolist(),
               "class_order": list(CLASSES), "fitting_feature_counts": train.tolist(),
               "validation_feature_counts": tune.tolist(),
               "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               "selection": "lowest validation cross-entropy"}
    atomic_json(output / "fit.json", metrics)
    return metrics
