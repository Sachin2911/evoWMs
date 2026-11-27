"""Reads the weights of the chosen Meta-World adapters: what the searches of different tasks found in common.

It reads final.npz beside final.json in fetched run folders and plays nothing. Only the
recipe's own searches with the region cost are read, so every adapter has the same 528
weights: a table of 8 lines (a gain and a shift for each of the 4 action numbers) by 65
columns (57 look-ahead numbers and the 8 memory numbers), and 8 fade weights.

It prints

    how alike      the cosine between the tables of two searches of the same task, between
                   the mean tables of two tasks, and between a table and steering's
    where          the share of the squared weights in each block of the table: gains and
                   shifts by what they read (the cost of the held action, cost changes,
                   reward changes, the memory)
    own or other   for the shift of an action number, the weight on the cost change of
                   pushing that same number up less the weight on pushing it down, beside
                   the same for the other numbers. Steering has -6 for its own and 0 for
                   the others

and with --out draws weights.pdf, the mean table over the tasks.

    python3 mw_weights.py ../results/mw7 ../results/breadth --out ../results/figures
"""

import argparse
import json
import pathlib

import numpy as np

from mw_table import RECIPE, arm_of

ACTION_NUMBERS, COLUMNS = 4, 65
BLOCKS = ('cost, held', 'cost change', 'reward change', 'memory')


def cosine(one, other):
    return float(one.ravel() @ other.ravel() / max(np.linalg.norm(one) * np.linalg.norm(other), 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('roots', nargs='+', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path, help='draw weights.pdf into this folder')
    args = parser.parse_args()

    from adapter import MemoryAdapter
    adapter = MemoryAdapter(ACTION_NUMBERS)
    names = adapter.names()
    block_of = np.array([next(index for index, block in enumerate(BLOCKS) if name.startswith(block)) for name in names])
    steering = adapter.table(adapter.steering())

    tables = {}
    for root in args.roots:
        for file in sorted(root.rglob('final.json')):
            final = json.loads(file.read_text())
            settings = final['settings']
            if (not final['task'].startswith('mw-') or arm_of(settings) != RECIPE or (settings.get('cost') or 'region') != 'region'
                    or not (file.parent / 'final.npz').exists()):
                continue
            weights = np.load(file.parent / 'final.npz')['weights']
            if weights.shape != (adapter.count,):
                continue
            tables.setdefault(final['task'], []).append(adapter.table(weights).astype(np.float64))
    tasks = sorted(tables)
    means = {task: np.mean(tables[task], 0) for task in tasks}
    everything = [table for task in tasks for table in tables[task]]
    print(f'{len(everything)} adapters of {len(tasks)} tasks')

    within = [cosine(a, b) for task in tasks for i, a in enumerate(tables[task]) for b in tables[task][i + 1:]]
    between = [cosine(means[a], means[b]) for i, a in enumerate(tasks) for b in tasks[i + 1:]]
    apart = [cosine(a, b) for i, one in enumerate(tasks) for other in tasks[i + 1:] for a in tables[one] for b in tables[other]]
    print('\n=== how alike: cosine between tables ===')
    if within:
        print(f'two searches of the same task      {np.mean(within):+.2f} (from {min(within):+.2f} to {max(within):+.2f}, {len(within)} pairs)')
    if apart:
        print(f'two searches of different tasks    {np.mean(apart):+.2f} (from {min(apart):+.2f} to {max(apart):+.2f}, {len(apart)} pairs)')
    if between:
        print(f'the mean tables of two tasks       {np.mean(between):+.2f} (from {min(between):+.2f} to {max(between):+.2f}, {len(between)} pairs)')
    with_steering = [cosine(table, steering) for table in everything]
    print(f'a table and steering\'s              {np.mean(with_steering):+.2f} (from {min(with_steering):+.2f} to {max(with_steering):+.2f})')
    overall = np.mean([means[task] for task in tasks], 0)
    print(f'the mean table over the tasks and steering\'s  {cosine(overall, steering):+.2f}')

    print('\n=== where the weights are: share of the squared weights, mean over the adapters ===')
    print(f'{"":8s}' + ''.join(f'{block:>16s}' for block in BLOCKS) + f'{"all":>10s}')
    shares = np.zeros((2, len(BLOCKS)))
    for table in everything:
        squared = table ** 2
        for line, rows in enumerate((slice(0, ACTION_NUMBERS), slice(ACTION_NUMBERS, None))):
            for index in range(len(BLOCKS)):
                shares[line, index] += squared[rows][:, block_of == index].sum() / squared.sum()
    shares /= len(everything)
    for line, kind in enumerate(('gains', 'shifts')):
        print(f'{kind:8s}' + ''.join(f'{share:16.1%}' for share in shares[line]) + f'{shares[line].sum():10.1%}')
    columns = np.array([(block_of == index).sum() for index in range(len(BLOCKS))])
    print(f'{"columns":8s}' + ''.join(f'{count:16d}' for count in columns) + f'   (even shares: {" ".join(f"{c / COLUMNS / 2:.1%}" for c in columns)} a kind)')

    print('\n=== own or other: a shift\'s weight on the cost change of pushing a number up, less on pushing it down, summed over the stretches ===')
    def pull(table, shifted, pushed):
        up = sum(table[ACTION_NUMBERS + shifted, column] for column, name in enumerate(names) if name.startswith(f'cost change, number {pushed} up'))
        down = sum(table[ACTION_NUMBERS + shifted, column] for column, name in enumerate(names) if name.startswith(f'cost change, number {pushed} down'))
        return up - down
    own_all, other_all = [], []
    for task in tasks:
        own = [np.mean([pull(table, number, number) for number in range(ACTION_NUMBERS)]) for table in tables[task]]
        other = [np.mean([pull(table, number, pushed) for number in range(ACTION_NUMBERS) for pushed in range(ACTION_NUMBERS) if pushed != number])
                 for table in tables[task]]
        own_all += own
        other_all += other
        print(f'{task:30s} own number {np.mean(own):+.3f}   other numbers {np.mean(other):+.3f}   ({len(own)} adapters)')
    below = int(np.sum(np.array(own_all) < 0))
    print(f'all: own number {np.mean(own_all):+.3f}, below zero for {below} of {len(own_all)} adapters; other numbers {np.mean(other_all):+.3f}')
    print(f'steering: own number {pull(steering, 0, 0) :+.3f}, other numbers {pull(steering, 0, 1):+.3f}')

    if args.out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        args.out.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(7.0, 1.9))
        most = np.abs(overall).max()
        image = axis.imshow(overall, cmap='RdBu_r', vmin=-most, vmax=most, aspect='auto', interpolation='nearest')
        axis.set_yticks(range(2 * ACTION_NUMBERS))
        axis.set_yticklabels([f'{kind} {number}' for kind in ('gain', 'shift') for number in range(ACTION_NUMBERS)], fontsize=7)
        axis.axhline(ACTION_NUMBERS - 0.5, color='black', lw=0.6)
        edges, labels, places = [], [], []
        for stretch in range(3):
            first = 19 * stretch
            for start, width, label in ((first, 1, 'c'), (first + 1, 9, 'cost changes'), (first + 10, 9, 'reward changes')):
                edges.append(start - 0.5)
                places.append(start + width / 2 - 0.5)
                labels.append(label)
        edges.append(56.5)
        places.append(60.5)
        labels.append('memory')
        for edge in edges[1:]:
            axis.axvline(edge, color='black', lw=0.9 if (edge + 0.5) % 19 == 0 or edge == 56.5 else 0.3)
        axis.set_xticks(places)
        axis.set_xticklabels(labels, fontsize=6.5)
        axis.tick_params(length=0)
        for stretch, text in enumerate(('decisions 1 to 5', 'decisions 6 to 10', 'decisions 11 to 15')):
            axis.text(19 * stretch + 9, -0.9, text, ha='center', va='bottom', fontsize=7.5)
        figure.colorbar(image, ax=axis, pad=0.01, fraction=0.025).ax.tick_params(labelsize=6.5)
        figure.savefig(args.out / 'weights.pdf', bbox_inches='tight', pad_inches=0.03)
        figure.savefig(args.out / 'weights.png', bbox_inches='tight', pad_inches=0.03, dpi=300)
        print('drew weights')


if __name__ == '__main__':
    main()
