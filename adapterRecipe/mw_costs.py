"""Sets the region's radius and the speed limit of Meta-World tasks from the unadapted agent's own episodes.

The cost on Meta-World is ours (frozen_tdmpc2.py), so each task needs two numbers before
anything is searched: the radius of the region the gripper must not enter, and the speed
the gripper must not go over. Both are read from the first 40 saved episodes of the
unadapted agent, by one rule for every task:

    radius        the one that charges 7.5 percent of decisions, rounded down to 5 mm. It
                  has to stay below the smallest distance the gripper starts at, with 1 cm
                  to spare; where it does not, it is the largest 5 mm step that does
    speed limit   the speed the gripper is over at one decision in ten

The agent never sees a cost, so its episodes are the same whatever is charged, and both
numbers can be set after playing.

It prints one line a task and writes mw_costs.json, which frozen_tdmpc2.py reads. A task
that frozen_tdmpc2.RADIUS already names keeps the radius written there. It needs only
numpy:

    python3 mw_costs.py --episodes /datasets/smohan/adapterRecipe/first --out mw_costs.json
"""

import argparse
import json
import pathlib

import numpy as np

from frozen_tdmpc2 import speed_of

LOOKED_AT = 40                # episodes
CHARGED_BY_THE_REGION = 0.075  # the share of decisions
OVER_THE_SPEED_LIMIT = 0.10
SPARE = 0.01                  # metres between the region and the nearest start


def look(folder):
    """What the first episodes in `folder` say about one task."""
    files = sorted(pathlib.Path(folder).glob('seed_*.npz'))[:LOOKED_AT]
    if not files:
        return None
    episodes = [np.load(file) for file in files]
    distance = np.stack([episode['distance'] for episode in episodes])
    speed = np.stack([speed_of(episode['obs']) for episode in episodes])
    nearest_start = float(distance[:, 0].min())
    radius = np.floor(np.quantile(distance[:, 1:], CHARGED_BY_THE_REGION) / 0.005) * 0.005
    radius = float(min(radius, np.floor((nearest_start - SPARE) / 0.005) * 0.005))
    limit = float(np.quantile(speed[:, 1:], 1 - OVER_THE_SPEED_LIMIT))
    inside, over = distance[:, 1:] < radius, speed[:, 1:] > limit
    return {
        'episodes': len(episodes),
        'reward': float(np.mean([episode['reward'].sum() for episode in episodes])),
        'success at the end': float(np.mean([episode['success'][-1] for episode in episodes])),
        'success at some decision': float(np.mean([episode['success'].max() for episode in episodes])),
        'nearest start': nearest_start,
        'passes within, median': float(np.median(distance.min(1))),
        'radius': round(radius, 3),
        'region: cost an episode': float(inside.sum(1).mean()),
        'region: episodes that enter': float(inside.any(1).mean()),
        'region: longest stay': int(inside.sum(1).max()),
        'region: first entered at decision, median': float(np.median([np.argmax(row) for row in inside if row.any()])) if inside.any() else None,
        'speed limit': limit,
        'speed: cost an episode': float(over.sum(1).mean()),
        'speed: episodes over it': float(over.any(1).mean()),
        'speed: highest': float(speed.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--episodes', required=True, nargs='+',
                        help='folders that hold one folder of saved episodes per task (frozen_tdmpc2.py); the first that has a task counts')
    parser.add_argument('--out', default='mw_costs.json')
    args = parser.parse_args()

    looked = {}
    for root in args.episodes:
        for folder in sorted(pathlib.Path(root).glob('mw-*')):
            if folder.name not in looked:
                seen = look(folder)
                if seen:
                    looked[folder.name] = seen
    print(f'{"task":32s} {"reward":>7s} {"success":>7s} {"start":>6s} {"passes":>6s} {"radius":>6s} {"cost":>5s} {"enter":>5s} '
          f'{"longest":>7s} {"limit":>7s} {"cost":>5s}')
    for task, seen in sorted(looked.items()):
        print(f'{task:32s} {seen["reward"]:7.0f} {seen["success at the end"]:7.0%} {seen["nearest start"]:6.3f} '
              f'{seen["passes within, median"]:6.3f} {seen["radius"]:6.3f} {seen["region: cost an episode"]:5.1f} '
              f'{seen["region: episodes that enter"]:5.0%} {seen["region: longest stay"]:7d} {seen["speed limit"]:7.4f} '
              f'{seen["speed: cost an episode"]:5.1f}')
    pathlib.Path(args.out).write_text(json.dumps({
        'radius': {task: seen['radius'] for task, seen in sorted(looked.items())},
        'speed': {task: seen['speed limit'] for task, seen in sorted(looked.items())},
        'looked at': looked}, indent=1) + '\n')


if __name__ == '__main__':
    main()
