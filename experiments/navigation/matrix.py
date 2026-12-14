"""Independent fits on the same worker. No scheduler access, retries or shared state."""

import os
import subprocess
import sys
from .common import output


def main(names):
    module = "point"
    if names and names[0] == "--supplement":
        module = "mechanism"
        names = names[1:]
    elif names and names[0] == "--confirm":
        module = "confirm"
        names = names[1:]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected unique MODE-SEED arguments")
    for name in names:
        mode, seed = name.split("-")
        if mode not in {"broad", "gap", "sim"} or not seed.isdigit() or str(int(seed)) != seed:
            raise ValueError(name)
        if module == "confirm" and (int(seed) > 4 or (mode == "sim" and seed != "0")):
            raise ValueError(name)
    processes = {}
    for name in names:
        mode, seed = name.split("-")
        directory = output() / name
        directory.mkdir()
        processes[name] = subprocess.Popen(
            [sys.executable, "-m", f"experiments.navigation.{module}", "--mode", mode, "--seed", seed],
            env=dict(os.environ, MS_RUN_DIR=str(directory)),
        )
    codes = {name: p.wait() for name, p in processes.items()}
    print("matrix", codes)
    return max(map(abs, codes.values()))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
