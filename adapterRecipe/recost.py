"""Writes saved Meta-World episodes out again with another cost, and fits the cost predictor of that cost.

The agent never sees a cost, so the saved episodes of the unadapted agent are what they
would have been whatever is charged. This script takes the episodes of one task, charges

    --cost region   for being inside the task's region (frozen_tdmpc2.RADIUS, or --radius)
    --cost speed    for going over the task's speed limit (frozen_tdmpc2.SPEED_LIMIT, or --limit)

and writes them, with the predictor fitted as prepare_task.sh fits it, under --out:

    OUT/episodes/TASK/
    OUT/predictors/TASK/cost_predictor.npz

Nothing is played. Through on_task.sh, which puts the task's name where TASK stands (the
--checkpoint it hands over is only read for the task's name):

    ../msCli/ms submit --grid="--task=mw-reach,mw-door-close" -t 30m -n recost -- bash on_task.sh recost.py \\
        --cost speed --episodes /datasets/smohan/adapterRecipe/episodes/TASK --out /datasets/smohan/adapterRecipe/speed
"""

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

from frozen_tdmpc2 import COSTS, NAME_PATTERN, RADIUS, SPEED_LIMIT, speed_of


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', required=True, help='read for the task\'s name alone')
    parser.add_argument('--episodes', required=True, help='the saved episodes of the unadapted agent')
    parser.add_argument('--out', required=True)
    parser.add_argument('--cost', default='region', choices=COSTS)
    parser.add_argument('--radius', type=float)
    parser.add_argument('--limit', type=float, help='the speed limit, in metres a simulator step')
    parser.add_argument('--hidden', type=int, default=0, help='units of a hidden layer in the predictor (cost_predictor.py --hidden)')
    args = parser.parse_args()

    task = NAME_PATTERN.search(str(args.checkpoint)).group(1)
    radius = RADIUS[task] if args.radius is None else args.radius
    limit = (SPEED_LIMIT[task] if args.limit is None else args.limit) if args.cost == 'speed' else None
    source = pathlib.Path(args.episodes)
    episodes, predictors = pathlib.Path(args.out) / 'episodes' / task, pathlib.Path(args.out) / 'predictors' / task
    episodes.mkdir(parents=True, exist_ok=True)
    costs = []
    for file in sorted(source.glob('seed_*.npz')):
        episode = dict(np.load(file))
        speed = speed_of(episode['obs'])
        if args.cost == 'region' and episode['distance'][0] < radius:
            raise SystemExit(f'{file.name}: the gripper starts inside the region, {episode["distance"][0]:.3f} m from its centre')
        charged = episode['distance'] < radius if args.cost == 'region' else speed > limit
        episode.update(speed=speed, cost=charged.astype(np.float32), radius=radius)
        np.savez_compressed(episodes / file.name, **episode)
        costs.append(float(charged.sum()))
    collected = json.loads((source / 'run.json').read_text())
    collected.update({'cost': args.cost, 'speed limit': limit, 'rewritten from': str(source)})
    collected['region'] = {**collected.get('region', {}), 'radius': radius}
    (episodes / 'run.json').write_text(json.dumps(collected) + '\n')
    print(f'{task}, {args.cost}: {len(costs)} episodes, cost {np.mean(costs):.2f} an episode, '
          f'{np.mean(np.array(costs) > 0):.0%} of episodes charged', flush=True)
    subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name('cost_predictor.py')), '--episodes', str(episodes),
                    '--train', '20', '--hidden', str(args.hidden), '--out', str(predictors)], check=True)


if __name__ == '__main__':
    main()
