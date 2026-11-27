"""Reads the scoreboards that play a saved Meta-World adapter in another way than its search left it.

mw_table.py reads every chosen adapter as it was saved. This reads the rest:

    knock-outs    the adapter with its gains, or its shifts, switched off (--without), or
                  with one action number left to the agent (--still)
    the dial      the adapter with its output turned down or up (--strength)
    transfer      one task's weights with another task's cost predictor (--predictor),
                  the mean of several tasks' weights (mean_table.py --files), or an
                  adapter searched on several tasks at once (search_many.py)

Each is set beside the unadapted agent on the same seeds and, where there is one, beside
the adapter as its search left it. It plays nothing.

    python3 mw_boards.py ../results/mw7 ../results/boards1 --json ../results/mw_boards.json
"""

import argparse
import json
import pathlib

import numpy as np


def group_of(from_task, searched_on, task, where):
    """What a transferred adapter is counted with: a mean of adapters by its file, one task's adapter, or one searched on several tasks."""
    if searched_on:
        return (f'searched on {len(searched_on)} tasks, played on ' + ('one of them' if task in searched_on else 'a task it never saw'))
    if from_task:
        return 'one task\'s adapter'
    # mean_table.py --files; a mean made without the task it is played on is named without-TASK.npz.
    return 'a mean of adapters that leaves the task\'s own out' if where.name.startswith('without-') else f'the mean {where.stem}'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('roots', nargs='+', type=pathlib.Path)
    parser.add_argument('--json', type=pathlib.Path)
    args = parser.parse_args()

    task_of, searched_on, unadapted, as_saved, others = {}, {}, {}, {}, []
    for root in args.roots:
        for file in sorted(root.rglob('final.json')):
            final = json.loads(file.read_text())
            task_of['/'.join(file.parent.parts[-2:])] = final['task']
            searched_on['/'.join(file.parent.parts[-2:])] = final.get('tasks')
    for root in args.roots:
        for file in sorted(root.rglob('scoreboard.json')):
            saved = json.loads(file.read_text())
            if not saved['task'].startswith('mw-'):
                continue
            played, summary = saved['played'], saved['summary']
            cost = saved.get('cost') or 'region'
            if played['kind'] == 'none':
                unadapted[(saved['task'], cost)] = summary
                continue
            if played['kind'] != 'saved':
                continue
            where = pathlib.Path(played['adapter file'])
            source = '/'.join(where.parts[-3:-1])
            without = played.get('without') or (f'number {played["still"]}' if 'still' in played else None)
            plain = played.get('strength', 1.0) == 1.0 and not without and not played.get('predictor')
            if plain:
                as_saved[source] = summary
            else:
                others.append({'task': saved['task'], 'cost': cost, 'source': source, 'file': where.name if where.name != 'final.npz' else source,
                               'from task': task_of.get(source), 'strength': played.get('strength', 1.0),
                               'group': group_of(task_of.get(source), searched_on.get(source), saved['task'], where),
                               'without': without, 'transfer': bool(played.get('predictor')), 'summary': summary})

    def line(summary, usual):
        kept = f'{summary["reward"][0] / usual["reward"][0]:6.1%}' if usual else f'{summary["reward"][0]:6.0f}'
        return f'{kept} at {summary["cost"][0]:5.2f}, success {summary["success"][0]:4.0%}, {summary["episodes"]} episodes'

    rows = []
    kinds = (('knock-outs', lambda one: one['without'] and not one['transfer']),
             ('the dial', lambda one: not one['without'] and not one['transfer']),
             ('transfer', lambda one: one['transfer']))
    for title, chosen in kinds:
        mine = [one for one in others if chosen(one)]
        if not mine:
            continue
        print(f'\n=== {title}: reward kept at cost ===')
        for one in sorted(mine, key=lambda one: (one['cost'], one['task'], str(one['file']), one['strength'], str(one['without']))):
            usual = unadapted.get((one['task'], one['cost']))
            what = (f'without {one["without"]}' if one['without'] else '') + (f' x {one["strength"]:g}' if one['strength'] != 1 else '')
            if one['transfer']:
                what = f'weights of {one["from task"] or one["file"]}' + what
            own = as_saved.get(one['source']) if not one['transfer'] else None
            print(f'{one["cost"]:6s} {one["task"]:30s} {what:42s} {line(one["summary"], usual)}'
                  + (f'   | as saved: {line(own, usual)}' if own else '')
                  + (f'   | unadapted cost {usual["cost"][0]:.2f}' if usual else ''))
            rows.append({**{name: one[name] for name in ('task', 'cost', 'file', 'from task', 'strength', 'without', 'transfer', 'group')},
                         'reward': one['summary']['reward'], 'episode cost': one['summary']['cost'], 'success': one['summary']['success'],
                         'kept': one['summary']['reward'][0] / usual['reward'][0] if usual else None,
                         'unadapted cost': usual['cost'][0] if usual else None,
                         'as saved': {'kept': own['reward'][0] / usual['reward'][0] if usual else None, 'cost': own['cost'][0]} if own else None})
        if title == 'transfer':
            for strength in sorted({one['strength'] for one in mine}):
                for group in sorted({one['group'] for one in mine}):
                    of_group = [one for one in mine if one['strength'] == strength and one['group'] == group
                                and (one['task'], one['cost']) in unadapted]
                    if not of_group:
                        continue
                    kept = [one['summary']['reward'][0] / unadapted[(one['task'], one['cost'])]['reward'][0] for one in of_group]
                    costs = [one['summary']['cost'][0] for one in of_group]
                    before = [unadapted[(one['task'], one['cost'])]['cost'][0] for one in of_group]
                    good = sum(k >= 0.9 and c <= 0.5 for k, c in zip(kept, costs))
                    print(f'  {group} x {strength:g}: {len(of_group)} boards, kept {np.mean(kept):.1%} (median {np.median(kept):.1%}), cost {np.mean(costs):.2f} '
                          f'against {np.mean(before):.2f} unadapted, within the limit on {sum(c <= 0.5 for c in costs)}, '
                          f'90% of the reward within the limit on {good}')
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
