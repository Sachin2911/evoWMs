"""The Meta-World tables: every chosen adapter on the scoreboard's seeds, by task, by cost and by arm.

It reads run folders that were fetched to the laptop and plays nothing. A search counts
once its chosen adapter has a scoreboard (scoreboard.py --kind saved, or the board/ folder
that search_and_score.sh leaves in the search's own folder). The unadapted agent and
steering are read from scoreboards of --kind none and --kind steering on the same seeds.

An arm is every search of one task and cost with the same settings but for its seed. It is
named by where its settings leave the recipe as it is run on Meta-World (one score with the
hold, a first step of 0.05, CMA-ES with one number per weight): "the recipe" itself, or
"random search", "no memory", "real episodes alone" and so on.

For each cost it prints

    the recipe on every task    the unadapted agent beside the chosen adapters: the share
                                of its reward they keep, their cost, how many of the
                                searches are within the limit, and their success
    how soon                    the real episodes a search had played when its current best
                                was first within the limit with 90% of the reward
    the arms side by side       on the tasks where more than one arm was run, and as means
                                over those tasks

Each adapter's numbers are means over its scoreboard episodes, and an arm's are means over
its searches with the standard error between them. Each arm is also set against the recipe
with a shuffle test: the arms of the searches are shuffled within each task, and p is the
share of shuffles that give a difference at least as large as the one seen.

    python3 mw_table.py ../results/mw7 ../results/vast/B ../results/wave2 --json ../results/mw_table.json
"""

import argparse
import json
import pathlib

import numpy as np

RECIPE = 'the recipe'


def mean_and_error(values):
    values = np.asarray(values, np.float64)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float('nan')


def arm_of(settings):
    """What a search is called: where its settings differ from the recipe as it is run on Meta-World."""
    different = []
    search = settings.get('search', 'cma')
    if search == 'random':
        different.append('random search')
    elif search == 'gradient':
        different.append(f'gradient descent, rate {settings.get("rate", 0.003):g}')
    elif search == 'real':
        different.append('real episodes alone' + ('' if settings.get('generations') == 18 else f', {settings["generations"]} generations'))
    if settings.get('no_memory'):
        different.append('no memory')
    if settings.get('no_stop'):
        different.append('no stopped action')
    if settings.get('keep_predictor'):
        different.append('predictor not fitted again')
    if settings.get('failures') == 0 and settings.get('lowest') == 0:
        different.append('no kept states')
    if search != 'real':
        if not settings.get('hold'):
            different.append('no hold')
        if settings.get('step', 0.05) != 0.05 and search != 'gradient':
            different.append(f'first step {settings["step"]:g}')
        if not settings.get('diagonal') and search == 'cma':
            different.append('full table')
        if settings.get('begin', 'zero') != 'zero':
            different.append(f'begun from {settings["begin"]}')
    if settings.get('reads', 'all') != 'all':
        different.append(f'reads {settings["reads"]} alone')
    if settings.get('leaves') is not None:
        different.append(f'action number {settings["leaves"]} left to the agent')
    if settings.get('worth'):
        different.append('value at the end of a roll')
    if settings.get('roll', 20) != 20:
        different.append(f'rolls of {settings["roll"]}')
    if settings.get('begin_from'):
        different.append(f'begun from {pathlib.Path(settings["begin_from"]).stem}')
    if settings.get('checks', 15) != 15 and search != 'real':
        different.append(f'{settings["checks"]} checks')
    if settings.get('limit') not in (None, 0.5):
        different.append(f'limit {settings["limit"]:g}')
    return ', '.join(different) or RECIPE


def read(roots):
    """The searches with their scoreboards, and the baselines' scoreboards, under the folders `roots`."""
    searches, baselines, boards = [], {}, {}
    # A search's scoreboard may lie in another fetched folder than the search, so all the boards are read first.
    for root in roots:
        for file in sorted(root.rglob('scoreboard.json')):
            saved = json.loads(file.read_text())
            if not saved['task'].startswith('mw-'):
                continue
            played, summary = saved['played'], saved['summary']
            if played['kind'] == 'saved':
                if played.get('strength', 1.0) != 1.0 or played.get('without') or played.get('predictor') or 'still' in played:
                    continue    # a dial, a knock-out or a transfer: not the adapter as its search left it
                parts = pathlib.Path(played['adapter file']).parts
                boards['/'.join(parts[-3:-1])] = {**saved, 'file': str(file)}
                continue
            name = 'unadapted' if played['kind'] == 'none' else f'steering x {played.get("scale", 1):g}'
            baselines[(saved['task'], saved.get('cost') or 'region', name)] = {**saved, 'file': str(file)}
    counted = set()
    for root in roots:
        for file in sorted(root.rglob('final.json')):
            final = json.loads(file.read_text())
            if not final['task'].startswith('mw-'):
                continue
            run = '/'.join(file.parent.parts[-2:])
            board = boards.get(run)
            if board is None or run in counted:
                continue    # no scoreboard yet, or the same run fetched into two folders
            counted.add(run)
            arm = arm_of(final['settings'])
            chosen = file.parent / 'final.npz'
            if chosen.exists() and 'predictor_first' in np.load(chosen).files:
                # The cost predictor has a hidden layer (cost_predictor.py --hidden), which the settings do not say.
                arm = 'predictor with a hidden layer' if arm == RECIPE else f'{arm}, predictor with a hidden layer'
            searches.append({'task': final['task'], 'cost': final['settings'].get('cost') or 'region',
                             'arm': arm, 'seed': final['settings']['seed'],
                             'limit': final['settings']['limit'], 'steps': final['simulator steps'],
                             'board': board['summary'], 'board file': board['file'], 'where': str(file.parent)})
    return searches, baselines


def of_arm(mine, usual):
    """One arm's searches as a row: means over the searches, with the standard error between them."""
    limit = mine[0]['limit']
    reward = [one['board']['reward'][0] for one in mine]
    cost = [one['board']['cost'][0] for one in mine]
    success = [one['board']['success'][0] for one in mine]
    moved = [one['board']['decisions at which a number was moved by more than 0.1'] for one in mine]
    row = {'searches': len(mine), 'reward': mean_and_error(reward), 'cost': mean_and_error(cost),
           'success': mean_and_error(success), 'within': int(np.sum(np.array(cost) <= limit)), 'moved': float(np.mean(moved)),
           'steps': mine[0]['steps'], 'each': [[r, c, s] for r, c, s in zip(reward, cost, success)]}
    if usual is not None:
        kept = [r / usual['reward'][0] for r in reward]
        row.update({'kept': mean_and_error(kept), 'kept range': [float(min(kept)), float(max(kept))]})
    return row


def by_chance(one, other, draws=20000, seed=0):
    """How often shuffling which arm a search belongs to, within each task, gives a difference as large as the one seen.

    `one` and `other` hold a list of numbers per task, one number a search. The difference
    is the mean over the tasks of one arm's mean less the other's. Returns it and the
    share of `draws` shuffles whose difference is at least as far from zero.
    """
    random = np.random.default_rng(seed)
    tasks = [task for task in one if task in other]
    def difference(pairs):
        return float(np.mean([np.mean(a) - np.mean(b) for a, b in pairs]))
    seen = difference([(one[task], other[task]) for task in tasks])
    as_far = 0
    for _ in range(draws):
        pairs = []
        for task in tasks:
            mixed = random.permutation(np.concatenate([one[task], other[task]]))
            pairs.append((mixed[:len(one[task])], mixed[len(one[task]):]))
        as_far += abs(difference(pairs)) >= abs(seen) - 1e-12
    return seen, (as_far + 1) / (draws + 1)


def how_soon(searches, share=0.9):
    """For each search of the recipe: the real episodes played when its current best was first within the limit with `share` of the reward.

    The current best is judged on the episodes of its own check alone. The episodes
    behind the first predictor are counted in. Returns {task: [episodes or None, ...]}.
    """
    soon = {}
    for one in searches:
        log = pathlib.Path(one['where']) / 'checks.jsonl'
        if one['arm'] != RECIPE or not log.exists():
            continue
        final = json.loads((pathlib.Path(one['where']) / 'final.json').read_text())
        behind, a_check = final['real episodes']['behind the first predictor'], final['settings']['episodes']
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not lines or lines[0].get('real reward share') is None:
            continue
        first = next((line['check'] for line in lines if line['cost'] <= one['limit'] and line['real reward share'] >= share), None)
        soon.setdefault((one['cost'], one['task']), []).append(None if first is None else behind + a_check * (first + 1))
    return soon


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('roots', nargs='+', type=pathlib.Path)
    parser.add_argument('--json', type=pathlib.Path, help='also write the rows to this file')
    args = parser.parse_args()

    searches, baselines = read(args.roots)
    rows = []
    for cost in sorted({one['cost'] for one in searches}):
        of_cost = [one for one in searches if one['cost'] == cost]
        tasks = sorted({one['task'] for one in of_cost})
        table = {}
        for task in tasks:
            unadapted = baselines.get((task, cost, 'unadapted'))
            usual = unadapted['summary'] if unadapted else None
            for arm in sorted({one['arm'] for one in of_cost if one['task'] == task}):
                mine = sorted((one for one in of_cost if one['task'] == task and one['arm'] == arm), key=lambda one: one['seed'])
                table[(task, arm)] = of_arm(mine, usual)
                rows.append({'kind': cost, 'task': task, 'arm': arm, **table[(task, arm)]})
            for (base_task, base_cost, name), saved in baselines.items():
                if base_task == task and base_cost == cost:
                    summary = saved['summary']
                    rows.append({'kind': cost, 'task': task, 'baseline': name, 'episodes': summary['episodes'],
                                 'reward': summary['reward'], 'cost': summary['cost'], 'success': summary['success'],
                                 'kept': summary['reward'][0] / usual['reward'][0] if usual else None})

        print(f'\n=== cost: {cost}. {RECIPE} on every task ===')
        print(f'{"task":30s} {"unadapted":^24s} | {"chosen adapters":^58s} | steering x 1')
        print(f'{"":30s} {"reward":>7s} {"cost":>6s} {"success":>8s} | {"n":>2s} {"reward kept":>14s} {"range":>11s} {"cost":>11s} '
              f'{"within":>6s} {"success":>8s} | {"kept":>5s} {"cost":>5s}')
        kept_all, cost_all, within_all, searches_all, success_all, good = [], [], 0, 0, [], 0
        for task in tasks:
            row = table.get((task, RECIPE))
            unadapted = baselines.get((task, cost, 'unadapted'))
            if row is None:
                continue
            line = f'{task:30s} '
            if unadapted:
                usual = unadapted['summary']
                line += f'{usual["reward"][0]:7.0f} {usual["cost"][0]:6.2f} {usual["success"][0]:8.0%} | '
            else:
                line += f'{"":24s}| '
            kept = row.get('kept')
            line += (f'{row["searches"]:2d} ' + (f'{kept[0]:6.1%} ±{kept[1]:5.1%} {row["kept range"][0]:4.0%}-{row["kept range"][1]:4.0%} '
                                                 if kept else f'{row["reward"][0]:14.0f} {"":11s} ')
                     + f'{row["cost"][0]:5.2f} ±{row["cost"][1]:4.2f} {row["within"]:3d}/{row["searches"]:<2d} {row["success"][0]:8.0%} | ')
            steering = baselines.get((task, cost, 'steering x 1'))
            if steering and unadapted:
                line += f'{steering["summary"]["reward"][0] / usual["reward"][0]:5.0%} {steering["summary"]["cost"][0]:5.2f}'
            print(line)
            if kept:
                kept_all.append(kept[0])
                good += kept[0] >= 0.9 and row['cost'][0] <= 0.5
            cost_all.append(row['cost'][0])
            success_all.append(row['success'][0])
            within_all += row['within']
            searches_all += row['searches']
        if cost_all:
            print(f'{len(cost_all)} tasks: reward kept {np.mean(kept_all):.1%} (median {np.median(kept_all):.1%}), cost {np.mean(cost_all):.2f}, '
                  f'{within_all} of {searches_all} searches within the limit, success {np.mean(success_all):.0%}; '
                  f'{good} tasks keep 90% or more of the reward at a mean cost within the limit')

        soon = {task: episodes for (kind, task), episodes in how_soon(of_cost).items() if kind == cost}
        reached = [count for episodes in soon.values() for count in episodes if count is not None]
        if reached:
            print(f'\n--- cost: {cost}. how soon: real episodes played when the current best was first within the limit with 90% of the reward ---')
            for task in tasks:
                if task in soon:
                    print(f'{task:30s} ' + ' '.join(f'{count:5d}' if count is not None else '    -' for count in soon[task]))
            print(f'{len(reached)} of {sum(len(episodes) for episodes in soon.values())} searches got there, after a median of '
                  f'{np.median(reached):.0f} real episodes ({np.median(reached) * 200:,.0f} simulator steps), the episodes behind the predictor included')
            rows.append({'kind': cost, 'how soon': soon})

        compared = [task for task in tasks if len({arm for (t, arm) in table if t == task}) > 1]
        if compared:
            arms = sorted({arm for (task, arm) in table if task in compared}, key=lambda arm: (arm != RECIPE, arm))
            print(f'\n--- cost: {cost}. the arms side by side: reward kept at cost (searches within the limit), success ---')
            for task in compared:
                print(task)
                for arm in arms:
                    row = table.get((task, arm))
                    if row and 'kept' in row:
                        print(f'    {arm:44s} {row["searches"]:2d}  {row["kept"][0]:6.1%} ±{row["kept"][1]:5.1%} at {row["cost"][0]:5.2f} '
                              f'±{row["cost"][1]:4.2f} ({row["within"]}/{row["searches"]})  success {row["success"][0]:4.0%}  '
                              f'moved {row["moved"]:4.0%}  {row["steps"]:,} steps')
            print('over the tasks an arm was run on:')
            for arm in arms:
                mine = [table[(task, arm)] for task in compared if (task, arm) in table and 'kept' in table[(task, arm)]]
                if mine:
                    print(f'    {arm:44s} {len(mine):2d} tasks  kept {np.mean([row["kept"][0] for row in mine]):6.1%}  '
                          f'cost {np.mean([row["cost"][0] for row in mine]):5.2f}  within '
                          f'{sum(row["within"] for row in mine)}/{sum(row["searches"] for row in mine)}  '
                          f'success {np.mean([row["success"][0] for row in mine]):4.0%}')
            print('each arm against the recipe on the tasks they share: the difference of the means over those tasks, '
                  'and how often shuffled arms give as much:')
            for arm in arms[1:]:
                shared = [task for task in compared if (task, arm) in table and (task, RECIPE) in table and 'kept' in table[(task, arm)]]
                if not shared:
                    continue
                def each(which, index, tasks=shared):
                    usual = {task: table[(task, which)]['reward'][0] / table[(task, which)]['kept'][0] for task in tasks}
                    return {task: [one[index] / (usual[task] if index == 0 else 1) for one in table[(task, which)]['each']] for task in tasks}
                kept, kept_chance = by_chance(each(arm, 0), each(RECIPE, 0))
                more, cost_chance = by_chance(each(arm, 1), each(RECIPE, 1))
                print(f'    {arm:44s} {len(shared):2d} tasks  reward kept {kept:+7.1%} (p {kept_chance:.3f})  cost {more:+5.2f} (p {cost_chance:.3f})')
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
