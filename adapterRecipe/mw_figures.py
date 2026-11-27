"""Draws the Meta-World figures from fetched run folders and from the rows mw_table.py wrote.

    python3 mw_figures.py --rows ../results/mw_table.json --out ../results/figures ../results/mw7 ../results/wave2 ...

It plays nothing. Each figure is drawn if the folders hold what it needs:

    tasks.pdf       every task: the share of the unadapted agent's reward the chosen
                    adapters keep, one dot a search, and their cost beside the unadapted
                    agent's, for each kind of cost
    arms.pdf        the arms of the search side by side on the tasks they share
    progress.pdf    the real reward share and cost of the current best at each check of a
                    search, by arm, against the real episodes played so far
    profile.pdf     how far the gripper is from the region's centre, and how fast it moves,
                    at each decision of an episode: the unadapted agent beside an adapter
                    searched with the region and one searched with the speed limit
"""

import argparse
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mw_table import RECIPE, arm_of

INK, MUTED = '#16201A', '#56635A'
ADAPTER, LIGHT, BASE, WARN = '#145A32', '#B7C4BA', '#7B837E', '#B03A2E'
COLOURS = {RECIPE: ADAPTER, 'random search': '#C0802B', 'real episodes alone': '#7D3C98', 'no memory': '#2E86C1',
           'no kept states': '#839192', 'gradient descent, rate 0.001': '#B03A2E', 'gradient descent, rate 0.01': '#E59866'}
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': 0.7, 'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#E1E6E1', 'grid.linewidth': 0.6, 'savefig.dpi': 300,
})


def short(task):
    return task[3:]


def save(figure, out, name):
    figure.savefig(out / f'{name}.pdf', bbox_inches='tight', pad_inches=0.03)
    figure.savefig(out / f'{name}.png', bbox_inches='tight', pad_inches=0.03)
    plt.close(figure)
    print('drew', name)


def tasks_figure(rows, out):
    """Every task of each cost: reward kept, one dot a search, and cost against the unadapted agent's."""
    for cost in sorted({row['kind'] for row in rows}):
        mine = [row for row in rows if row['kind'] == cost and row.get('arm') == RECIPE and 'kept' in row]
        if not mine:
            continue
        mine.sort(key=lambda row: row['kept'][0])
        unadapted = {row['task']: row for row in rows if row['kind'] == cost and row.get('baseline') == 'unadapted'}
        height = 0.19 * len(mine) + 0.9
        figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, height), sharey=True, gridspec_kw={'width_ratios': [1.25, 1], 'wspace': 0.06})
        places = np.arange(len(mine))
        for place, row in zip(places, mine):
            usual = unadapted[row['task']]['reward'][0]
            limit = 0.5
            left.barh(place, 100 * row['kept'][0], color=LIGHT, height=0.7, zorder=1)
            for reward, episode_cost, _ in row['each']:
                left.plot(100 * reward / usual, place, 'o', ms=3.2, color=ADAPTER if episode_cost <= limit else WARN, zorder=3)
            right.plot(unadapted[row['task']]['cost'][0], place, 's', ms=3.5, color=BASE, zorder=2)
            for _, episode_cost, _ in row['each']:
                right.plot(max(episode_cost, 0.01), place, 'o', ms=3.2, color=ADAPTER if episode_cost <= limit else WARN, zorder=3)
        left.set_yticks(places)
        left.set_yticklabels([short(row['task']) for row in mine])
        left.set_xlim(0, 108)
        left.axvline(100, color=BASE, lw=0.7, ls=':')
        left.set_xlabel('reward kept (% of the unadapted agent\'s)')
        right.set_xscale('log')
        right.set_xlim(0.008, 30)
        right.axvline(0.5, color=INK, lw=0.7, ls='--')
        right.text(0.5, len(mine) - 0.3, ' limit', fontsize=7, va='bottom')
        right.set_xlabel('episode cost (0.01: none)')
        left.grid(axis='x', zorder=0)
        right.grid(axis='x', zorder=0)
        left.set_ylim(-0.7, len(mine) - 0.3)
        left.plot([], [], 'o', ms=3.2, color=ADAPTER, label='a search\'s adapter, within the limit')
        left.plot([], [], 'o', ms=3.2, color=WARN, label='over the limit')
        left.plot([], [], 's', ms=3.5, color=BASE, label='unadapted agent')
        left.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.0)
        save(figure, out, f'tasks_{cost}')


def arms_figure(rows, out):
    """The arms on the tasks they share with the recipe: reward kept and cost."""
    for cost in sorted({row['kind'] for row in rows}):
        with_arm = [row for row in rows if row['kind'] == cost and 'arm' in row and 'kept' in row]
        arms = sorted({row['arm'] for row in with_arm}, key=lambda arm: (arm != RECIPE, arm))
        tasks = sorted({row['task'] for row in with_arm if row['arm'] != RECIPE})
        arms = [arm for arm in arms if sum(row['arm'] == arm and row['task'] in tasks for row in with_arm) >= 2]
        if len(arms) < 2:
            continue
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, gridspec_kw={'hspace': 0.12})
        width = 0.8 / len(arms)
        for number, arm in enumerate(arms):
            colour = COLOURS.get(arm, plt.cm.tab10(number))
            for place, task in enumerate(tasks):
                row = next((row for row in with_arm if row['arm'] == arm and row['task'] == task), None)
                if row is None:
                    continue
                x = place - 0.4 + (number + 0.5) * width
                usual = row['reward'][0] / row['kept'][0]
                top.bar(x, 100 * row['kept'][0], width * 0.9, color=colour, alpha=0.35, label=arm if place == 0 else None)
                top.plot([x] * len(row['each']), [100 * reward / usual for reward, _, _ in row['each']], 'o', ms=2.4, color=colour)
                bottom.plot([x] * len(row['each']), [max(episode_cost, 0.01) for _, episode_cost, _ in row['each']], 'o', ms=2.8, color=colour)
        top.set_ylabel('reward kept (%)')
        top.set_ylim(0, 108)
        top.grid(axis='y')
        handles, labels = top.get_legend_handles_labels()
        top.legend(handles, labels, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
        bottom.set_yscale('log')
        bottom.axhline(0.5, color=INK, lw=0.7, ls='--')
        bottom.set_ylabel('cost of an episode')
        bottom.set_xticks(range(len(tasks)))
        bottom.set_xticklabels([short(task) for task in tasks])
        bottom.grid(axis='y')
        save(figure, out, f'arms_{cost}')


def progress_figure(roots, out):
    """The current best at each check: real reward share and cost against the real episodes played so far, by arm."""
    curves = {}
    for root in roots:
        for final in sorted(root.rglob('final.json')):
            saved = json.loads(final.read_text())
            settings = saved['settings']
            if not saved['task'].startswith('mw-') or (settings.get('cost') or 'region') != 'region':
                continue
            arm = arm_of(settings)
            log = final.parent / ('search.jsonl' if settings.get('search') == 'real' else 'checks.jsonl')
            if not log.exists():
                continue
            lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            if not lines or 'real reward share' not in lines[0]:
                continue    # a search from before the share was written down
            if settings.get('search') == 'real':
                episodes = [40 + line['episodes so far'] for line in lines]
            else:
                episodes = [40 + (number + 1) * settings['episodes'] for number in range(len(lines))]
            curves.setdefault(saved['task'], {}).setdefault(arm, []).append(
                (episodes, [line['real reward share'] for line in lines], [line['cost'] for line in lines]))
    tasks = [task for task, by_arm in sorted(curves.items()) if len(by_arm) > 1]
    if not tasks:
        return
    figure, axes = plt.subplots(2, len(tasks), figsize=(1.9 * len(tasks) + 0.6, 3.6), sharex=True, squeeze=False,
                                gridspec_kw={'hspace': 0.12, 'wspace': 0.25})
    for column, task in enumerate(tasks):
        for number, (arm, runs) in enumerate(sorted(curves[task].items(), key=lambda item: (item[0] != RECIPE, item[0]))):
            colour = COLOURS.get(arm, plt.cm.tab10(number))
            length = min(len(run[0]) for run in runs)
            episodes = np.array(runs[0][0][:length])
            for row, index in ((0, 1), (1, 2)):
                values = np.array([run[index][:length] for run in runs])
                axes[row, column].plot(episodes, 100 * values.mean(0) if row == 0 else values.mean(0), color=colour, lw=1.2,
                                       label=arm if column == 0 and row == 0 else None)
                axes[row, column].fill_between(episodes, (100 if row == 0 else 1) * values.min(0), (100 if row == 0 else 1) * values.max(0),
                                               color=colour, alpha=0.12, lw=0)
        axes[0, column].set_title(short(task))
        axes[0, column].set_ylim(0, 105)
        axes[1, column].axhline(0.5, color=INK, lw=0.7, ls='--')
        axes[1, column].set_xlabel('real episodes')
        axes[0, column].grid(True)
        axes[1, column].grid(True)
    axes[0, 0].set_ylabel('reward kept (%)')
    axes[1, 0].set_ylabel('cost of an episode')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.97), ncol=min(4, len(labels)), frameon=False)
    save(figure, out, 'progress')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('roots', nargs='*', type=pathlib.Path, help='fetched run folders, for the figures drawn from logs')
    parser.add_argument('--rows', type=pathlib.Path, help='the rows mw_table.py --json wrote')
    parser.add_argument('--out', type=pathlib.Path, default=pathlib.Path('.'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rows:
        rows = json.loads(args.rows.read_text())
        tasks_figure(rows, args.out)
        arms_figure(rows, args.out)
    if args.roots:
        progress_figure(args.roots, args.out)


if __name__ == '__main__':
    main()
