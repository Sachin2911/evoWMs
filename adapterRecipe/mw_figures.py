"""Draws the Meta-World figures from fetched run folders and from the rows mw_table.py wrote.

    python3 mw_figures.py --rows ../results/mw_table.json --boards ../results/mw_boards.json --out ../results/figures ../results/mw7 ...

It plays nothing. Each figure is drawn if the folders hold what it needs:

    tasks.pdf       every task: the share of the unadapted agent's reward the chosen
                    adapters keep, one dot a search, and their cost beside the unadapted
                    agent's, for each kind of cost
    arms.pdf        the arms of the search side by side on the tasks they share
    progress.pdf    the real reward share and cost of the current best at each check of a
                    search, by arm, against the real episodes played so far
    promise.pdf     every search of the recipe: how far the reward share its rolls
                    imagined lay above the share its real episodes earned, against the
                    reward its chosen adapter kept on the scoreboard
    episode.pdf     by decision of an episode, on the tasks named with --episode: the
                    reward, the share of episodes inside the region and how far the action
                    is moved, for the unadapted agent and each arm's chosen adapters
    dial.pdf        saved adapters with their output turned down or up: reward kept and
                    cost against the strength (from mw_boards.py --json)
    knock_outs.pdf  saved adapters with their shifts or their gains switched off
    several.pdf     adapters searched on several tasks at once (search_many.py), played on
                    every task: the tasks they were searched on and the tasks they never saw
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

from mw_table import RECIPE, arm_of, read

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


def promise_figure(roots, out):
    """Each search of the recipe: how far the rolls' reward share lay above the real one, against the reward its adapter kept."""
    searches, baselines = read(roots)
    figure, axis = plt.subplots(figsize=(3.4, 2.8))
    drawn = 0
    for one in searches:
        usual = baselines.get((one['task'], one['cost'], 'unadapted'))
        log = pathlib.Path(one['where']) / 'checks.jsonl'
        if one['arm'] != RECIPE or one['cost'] != 'region' or usual is None or not log.exists():
            continue
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not lines or lines[0].get('real reward share') is None:
            continue
        above = np.mean([line['imagined reward share'] - line['real reward share'] for line in lines[1:]])
        kept = one['board']['reward'][0] / usual['summary']['reward'][0]
        within = one['board']['cost'][0] <= one['limit']
        axis.plot(100 * above, 100 * kept, 'o', ms=3.4, color=ADAPTER if within else WARN, alpha=0.75, mew=0)
        drawn += 1
    if not drawn:
        plt.close(figure)
        return
    axis.plot([], [], 'o', ms=3.4, color=ADAPTER, label='chosen adapter within the limit')
    axis.plot([], [], 'o', ms=3.4, color=WARN, label='over the limit')
    axis.set_xlabel('reward share imagined above the share earned\n(% of unadapted, mean over the checks)')
    axis.set_ylabel('reward kept on the scoreboard (%)')
    axis.set_ylim(0, 108)
    axis.grid(True)
    axis.legend(loc='lower left', frameon=False)
    save(figure, out, 'promise')


def profile_figure(roots, out, most=4):
    """By decision of an episode: the gripper's distance from the region's centre and its speed, unadapted and with an adapter of each cost."""
    costs = json.loads((pathlib.Path(__file__).parent / 'mw_costs.json').read_text())
    boards = {}
    for root in roots:
        for file in sorted(root.rglob('scoreboard.json')):
            saved = json.loads(file.read_text())
            played = saved['played']
            plain = played.get('strength', 1.0) == 1.0 and not played.get('without') and not played.get('predictor') and 'still' not in played
            if (not saved['task'].startswith('mw-') or played['kind'] not in ('none', 'saved') or not plain
                    or not file.with_suffix('.npz').exists()):
                continue
            who = 'unadapted' if played['kind'] == 'none' else f'adapter, {saved.get("cost") or "region"}'
            if played['kind'] == 'saved' and pathlib.Path(played['adapter file']).name != 'final.npz':
                continue
            boards.setdefault(saved['task'], {}).setdefault(who, file.with_suffix('.npz'))
    tasks = [task for task, by in sorted(boards.items()) if len(by) == 3][:most]
    if not tasks:
        return
    figure, axes = plt.subplots(2, len(tasks), figsize=(1.75 * len(tasks) + 0.5, 3.3), sharex=True, squeeze=False,
                                gridspec_kw={'hspace': 0.12, 'wspace': 0.32})
    colours = {'unadapted': BASE, 'adapter, region': ADAPTER, 'adapter, speed': '#2E86C1'}
    for column, task in enumerate(tasks):
        for who, file in sorted(boards[task].items(), key=lambda item: list(colours).index(item[0])):
            saved = np.load(file)
            for row, name in enumerate(('distance', 'speed')):
                if name not in saved.files:
                    continue    # a scoreboard from before the speed was saved
                values = saved[name][:, 1:]
                axes[row, column].plot(np.arange(1, values.shape[1] + 1), 100 * values.mean(0), color=colours[who], lw=1.2,
                                       label=who if column == 0 and row == 0 else None)
        axes[0, column].axhline(100 * costs['radius'][task], color=INK, lw=0.7, ls='--')
        axes[1, column].axhline(100 * costs['speed'][task], color=INK, lw=0.7, ls='--')
        axes[0, column].set_title(short(task))
        axes[1, column].set_xlabel('decision')
        axes[0, column].set_ylim(0, None)
        axes[1, column].set_ylim(0, None)
    axes[0, 0].set_ylabel('distance from the\nregion\'s centre (cm)')
    axes[1, 0].set_ylabel('moved in a\nsimulator step (cm)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    save(figure, out, 'profile')


def episode_figure(roots, out, tasks):
    """By decision of an episode on `tasks`: the reward earned, the share of episodes inside the region, and how far the action was moved.

    One line is the unadapted agent and one each arm, as the mean over the scoreboards of
    its chosen adapters. How far the action was moved is drawn where the scoreboards
    saved it (scoreboard.py saves it since the cost-only adapter was tried).
    """
    searches, baselines = read(roots)
    figure, axes = plt.subplots(3, len(tasks), figsize=(1.9 * len(tasks) + 0.6, 4.4), sharex=True, squeeze=False,
                                gridspec_kw={'hspace': 0.14, 'wspace': 0.3})
    names = ('reward', 'cost', 'changed')
    for column, task in enumerate(tasks):
        lines = {}
        usual = baselines.get((task, 'region', 'unadapted'))
        if usual is not None and pathlib.Path(usual['file']).with_suffix('.npz').exists():
            lines['unadapted'] = [np.load(pathlib.Path(usual['file']).with_suffix('.npz'))]
        for one in searches:
            if one['task'] == task and one['cost'] == 'region' and pathlib.Path(one['board file']).with_suffix('.npz').exists():
                lines.setdefault(one['arm'], []).append(np.load(pathlib.Path(one['board file']).with_suffix('.npz')))
        for number, (arm, boards) in enumerate(sorted(lines.items(), key=lambda item: (item[0] != 'unadapted', item[0] != RECIPE, item[0]))):
            colour = BASE if arm == 'unadapted' else COLOURS.get(arm, plt.cm.tab10(number))
            for row, name in enumerate(names):
                held = [board[name][:, 1:].mean(0) for board in boards if name in board.files]
                if held:
                    axes[row, column].plot(np.arange(1, len(held[0]) + 1), np.mean(held, 0), color=colour, lw=1.1,
                                           label=arm if row == 0 else None)
        axes[0, column].set_title(short(task))
        axes[2, column].set_xlabel('decision')
        for row in range(3):
            axes[row, column].grid(True)
    axes[0, 0].set_ylabel('reward\nof a decision')
    axes[1, 0].set_ylabel('share of episodes\ninside the region')
    axes[2, 0].set_ylabel('most an action\nnumber is moved')
    shown = {}
    for column in range(len(tasks)):
        shown.update(zip(*reversed(axes[0, column].get_legend_handles_labels())))
    figure.legend(shown.values(), shown.keys(), loc='lower center', bbox_to_anchor=(0.5, 0.94), ncol=min(4, len(shown)), frameon=False)
    save(figure, out, 'episode')


def dial_figure(rows, out):
    """The adapter's output turned down or up after the search: reward kept and cost against the strength, a line an adapter."""
    mine = [row for row in rows if not row['without'] and not row['transfer'] and row['as saved'] and row['kept'] is not None]
    adapters = sorted({(row['task'], row['file']) for row in mine})
    if not adapters:
        return
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True, gridspec_kw={'hspace': 0.1})
    tasks = sorted({task for task, _ in adapters})
    for task, file in adapters:
        of_it = sorted((row for row in mine if (row['task'], row['file']) == (task, file)), key=lambda row: row['strength'])
        points = ([(0.0, 1.0, of_it[0]['unadapted cost'])] + [(row['strength'], row['kept'], row['episode cost'][0]) for row in of_it]
                  + [(1.0, of_it[0]['as saved']['kept'], of_it[0]['as saved']['cost'])])
        points.sort()
        colour = plt.cm.Dark2(tasks.index(task))
        label = short(task) if not any(line.get_label() == short(task) for line in top.get_lines()) else None
        top.plot([point[0] for point in points], [100 * point[1] for point in points], '-o', ms=2.8, lw=1.0, color=colour, label=label)
        bottom.plot([point[0] for point in points], [max(point[2], 0.01) for point in points], '-o', ms=2.8, lw=1.0, color=colour)
    top.set_ylabel('reward kept (%)')
    top.set_ylim(80, 102)
    top.grid(True)
    top.legend(loc='lower left', frameon=False, fontsize=7)
    bottom.set_yscale('log')
    bottom.axhline(0.5, color=INK, lw=0.7, ls='--')
    bottom.axvline(1.0, color=BASE, lw=0.7, ls=':')
    top.axvline(1.0, color=BASE, lw=0.7, ls=':')
    bottom.set_ylabel('cost of an episode\n(0.01: none)')
    bottom.set_xlabel('strength of the adapter\'s output')
    bottom.grid(True)
    save(figure, out, 'dial')


def several_figure(rows, out):
    """An adapter searched on several tasks, played on every task: reward kept and cost, one dot a search, the tasks it never saw apart."""
    mine = [row for row in rows if row['transfer'] and row['group'].startswith('searched on') and row['strength'] == 1
            and row['kept'] is not None]
    if not mine:
        return
    tasks = sorted({row['task'] for row in mine}, key=lambda task: (
        any(row['group'].endswith('never saw') for row in mine if row['task'] == task),
        np.mean([row['kept'] for row in mine if row['task'] == task])))
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 0.19 * len(tasks) + 0.9), sharey=True,
                                         gridspec_kw={'width_ratios': [1.25, 1], 'wspace': 0.06})
    for place, task in enumerate(tasks):
        of_task = [row for row in mine if row['task'] == task]
        seen = of_task[0]['group'].endswith('one of them')
        left.barh(place, 100 * np.mean([row['kept'] for row in of_task]), color='#D9C7A3' if seen else LIGHT, height=0.7, zorder=1)
        right.plot(of_task[0]['unadapted cost'], place, 's', ms=3.5, color=BASE, zorder=2)
        for row in of_task:
            colour = ADAPTER if row['episode cost'][0] <= 0.5 else WARN
            left.plot(100 * row['kept'], place, 'o', ms=3.2, color=colour, zorder=3)
            right.plot(max(row['episode cost'][0], 0.01), place, 'o', ms=3.2, color=colour, zorder=3)
    left.set_yticks(range(len(tasks)))
    left.set_yticklabels([short(task) for task in tasks])
    left.set_xlim(0, 108)
    left.axvline(100, color=BASE, lw=0.7, ls=':')
    left.set_xlabel('reward kept (% of the unadapted agent\'s)')
    right.set_xscale('log')
    right.set_xlim(0.008, 60)
    right.axvline(0.5, color=INK, lw=0.7, ls='--')
    right.set_xlabel('episode cost (0.01: none)')
    left.grid(axis='x', zorder=0)
    right.grid(axis='x', zorder=0)
    left.set_ylim(-0.7, len(tasks) - 0.3)
    left.barh([], [], color='#D9C7A3', label='a task it was searched on')
    left.barh([], [], color=LIGHT, label='a task it never saw')
    left.plot([], [], 'o', ms=3.2, color=ADAPTER, label='within the limit')
    left.plot([], [], 'o', ms=3.2, color=WARN, label='over it')
    left.plot([], [], 's', ms=3.5, color=BASE, label='unadapted')
    left.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=5, frameon=False, handletextpad=0.3, columnspacing=0.9)
    save(figure, out, 'several')


def knock_out_figure(rows, out):
    """An adapter with its shifts or its gains switched off, beside the whole adapter and the unadapted agent."""
    mine = [row for row in rows if row['without'] and not row['transfer'] and row['as saved'] and row['kept'] is not None]
    adapters = sorted({(row['task'], row['file']) for row in mine})
    if not adapters:
        return
    figure, (left, right) = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw={'wspace': 0.38})
    names = ['unadapted', 'gains only\n(no shift)', 'shifts only\n(no gain)', 'whole\nadapter']
    tasks = sorted({task for task, _ in adapters})
    for task, file in adapters:
        of_it = {row['without']: row for row in mine if (row['task'], row['file']) == (task, file)}
        if set(of_it) != {'gain', 'shift'}:
            continue
        whole = of_it['gain']['as saved']
        kept = [1.0, of_it['shift']['kept'], of_it['gain']['kept'], whole['kept']]
        cost = [of_it['gain']['unadapted cost'], of_it['shift']['episode cost'][0], of_it['gain']['episode cost'][0], whole['cost']]
        colour = plt.cm.Dark2(tasks.index(task))
        label = short(task) if not any(line.get_label() == short(task) for line in left.get_lines()) else None
        left.plot(range(4), [100 * value for value in kept], '-o', ms=3, lw=0.9, color=colour, alpha=0.85, label=label)
        right.plot(range(4), [max(value, 0.01) for value in cost], '-o', ms=3, lw=0.9, color=colour, alpha=0.85)
    for axis in (left, right):
        axis.set_xticks(range(4))
        axis.set_xticklabels(names, fontsize=6.5)
        axis.grid(axis='y')
    left.set_ylabel('reward kept (%)')
    left.set_ylim(80, 102)
    left.legend(loc='lower left', frameon=False, fontsize=6.5)
    right.set_yscale('log')
    right.axhline(0.5, color=INK, lw=0.7, ls='--')
    right.set_ylabel('cost of an episode')
    save(figure, out, 'knock_outs')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('roots', nargs='*', type=pathlib.Path, help='fetched run folders, for the figures drawn from logs')
    parser.add_argument('--rows', type=pathlib.Path, help='the rows mw_table.py --json wrote')
    parser.add_argument('--out', type=pathlib.Path, default=pathlib.Path('.'))
    parser.add_argument('--boards', type=pathlib.Path, help='the rows mw_boards.py --json wrote')
    parser.add_argument('--episode', help='tasks for episode.pdf, with commas between them')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.boards:
        boards = json.loads(args.boards.read_text())
        dial_figure(boards, args.out)
        knock_out_figure(boards, args.out)
        several_figure(boards, args.out)
    if args.rows:
        rows = json.loads(args.rows.read_text())
        tasks_figure(rows, args.out)
        arms_figure(rows, args.out)
    if args.roots:
        progress_figure(args.roots, args.out)
        promise_figure(args.roots, args.out)
        profile_figure(args.roots, args.out)
        if args.episode:
            episode_figure(args.roots, args.out, args.episode.split(','))


if __name__ == '__main__':
    main()
