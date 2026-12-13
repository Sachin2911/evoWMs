"""Independent fits on the same worker. No scheduler access, retries or shared state."""
import os
import subprocess
import sys
from .common import output


def main(names):
    processes = {}
    for name in names:
        mode, seed = name.split('-')
        if mode not in {'broad','gap','sim'} or not seed.isdigit() or name in processes:
            raise ValueError(name)
        directory = output()/name
        directory.mkdir()
        processes[name] = subprocess.Popen(
            [sys.executable, '-m', 'experiments.navigation.point','--mode',mode,'--seed',seed],
            env=dict(os.environ,MS_RUN_DIR=str(directory)))
    codes = {name:p.wait() for name,p in processes.items()}
    print('matrix', codes)
    return max(map(abs,codes.values()))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
