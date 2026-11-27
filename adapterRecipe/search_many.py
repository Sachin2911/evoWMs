"""One adapter searched on several Meta-World tasks at once: the recipe of search.py with one CMA-ES and a score per task.

Every task has its own frozen TD-MPC2 agent, world model, cost predictor, starting
states, price and hold, exactly as a search of that task alone has them. What is shared
is the adapter: one row of weights, proposed by one CMA-ES. A candidate is rolled in every
task's world model and its score is the mean of its scores there:

    score in a task     reward share - price x cost share - hold x change
    score               the mean over the tasks

At a check the current best plays real episodes of every task. Each task's episodes set
that task's price and hold, are fitted by that task's cost predictor, and give that
task's kept starting states, as in search.py with --cautious --damped --hold.

At the end the three checked adapters that were within the limit on the most tasks, and
among those kept the most reward, play further episodes of every task, and the best of
them by the same order is chosen.

The adapter it saves is played on a task, one it was searched on or another, with that
task's own cost predictor:

    bash on_task.sh scoreboard.py --kind saved --adapter RUN/final.npz --predictor PREDICTOR --task=mw-hammer

It is run through on_task.sh with the first task named twice, which gives it the folders
of the checkpoints and of the predictors:

    bash on_task.sh search_many.py --predictor PREDICTOR --task=mw-reach \\
        --tasks mw-reach,mw-door-close,mw-faucet-open,mw-button-press-topdown --seed 0

It writes what search.py writes, with one entry per task where search.py has one number:
search.jsonl, checks.jsonl, adapters/check_NN.npz, final.npz and final.json.
"""

import argparse
import json
import os
import pathlib
import time

import numpy as np

import adapter as adapters
from cma import CMA
from imagine import Imagination
from look_ahead import measured_by_stretch
from search import MOST_THE_PRICE_CHANGES, drawn, judged, only, places, player_of, together


class Task:
    """Everything a search keeps for one task: the agent, the predictor, the starting states, the price and the hold."""

    def __init__(self, checkpoint, predictor_file, adapter, args, episodes_to_come):
        from cost_predictor import files_of, read, windows
        predictor, self.trained, _ = read(predictor_file, checkpoint)
        if self.trained['ahead'] != 0:
            raise SystemExit('the look-ahead needs a predictor of the cost of arriving in a state (--ahead 0)')
        for_gpu = {name: predictor[name] for name in predictor if name != 'ahead'}
        began_with = [file for part in ('validation', 'training') for file in files_of(self.trained, part)]
        training = files_of(self.trained, 'training')

        self.player = player_of(checkpoint)
        self.frozen = self.player.frozen
        self.name = self.player.task
        if self.player.action_numbers != adapter.action_numbers:
            raise SystemExit(f'{self.name} has {self.player.action_numbers} action numbers and the adapter {adapter.action_numbers}')
        self.limit = self.player.cost_limit if args.limit is None else args.limit
        self.adapter, self.args, self._windows = adapter, args, windows
        self.fixed = {'predictor': for_gpu,
                      'sizes': measured_by_stretch(self.frozen, for_gpu, training, adapter.lengths, adapter.stop, adapter.roll, None)}
        self.before, self.empty = max(adapter.lengths), adapter.start()
        self.act = adapter.compiled(self.frozen)

        unadapted = [np.load(file) for file in began_with]
        seen = [places(self.frozen, episode, self.before, self.empty) for episode in unadapted]
        self.latest = together([states for states, _ in seen])
        self.failures = together([only(states, failed) for states, failed in seen])
        self.lowest = None
        self.unadapted_cost = float(np.mean([episode['cost'].sum() for episode in unadapted]))
        self.unadapted_reward = float(np.mean([episode['reward'].sum() for episode in unadapted]))
        self.decisions = len(unadapted[0]['cost']) - 1
        self.behind_predictor = len(began_with)

        first_rows = [self._rows(np.load(file)) for file in training]
        most_rows = sum(len(amount) for _, amount in first_rows) + episodes_to_come * self.decisions
        self.numbers = np.zeros((most_rows, first_rows[0][0].shape[1]), np.float32)
        self.amounts = np.zeros(most_rows, np.float32)
        self.filled = 0
        for numbers, amounts in first_rows:
            self._take_in(numbers, amounts)

        self.price, self.most, self.was_beyond = 1.0, MOST_THE_PRICE_CHANGES, None
        self.hold, self.most_hold, self.was_short = 1.0, MOST_THE_PRICE_CHANGES, None
        self.seeds = iter(range(100000 + 1000 * args.seed, 10 ** 9))
        self.starts = self.memory = None
        self.imagination = None

    def _rows(self, episode):
        entries, amount, _ = self._windows(episode['cost'], 0)
        return self.frozen.rows(self.frozen.kept(episode, entries)), amount

    def _take_in(self, numbers, amounts):
        self.numbers[self.filled:self.filled + len(amounts)], self.amounts[self.filled:self.filled + len(amounts)] = numbers, amounts
        self.filled += len(amounts)

    def rolled(self, rows, random=None):
        """The shares of each row of weights against the unadapted roll, from this generation's starting states.

        With `random` new starting states are drawn first; without it the last ones are used again.
        """
        args = self.args
        if random is not None:
            kept = [(self.failures, args.failures), (self.lowest, args.lowest)]
            self.starts, self.memory = drawn(self.frozen, self.latest, kept, args.starts, random)
            if self.imagination is None:
                self.imagination = Imagination(self.frozen, self.adapter, self.fixed, self.starts)
        zero = np.zeros((1, self.adapter.count), np.float32)
        rolls = self.imagination.roll_together(np.concatenate([zero, np.asarray(rows, np.float32)]), args.roll,
                                               self.starts, self.fixed, self.memory)
        reference, shares = rolls[0], []
        for roll in rolls[1:]:
            earned, usual = roll['reward'].mean(), reference['reward'].mean()
            shares.append({'reward': float(1 + (earned - usual) / max(abs(usual), 1e-9)),
                           'cost': float(roll['cost'].mean() / max(reference['cost'].mean(), 1e-9)),
                           'change': float(roll['change'].mean())})
        return shares

    def score(self, share):
        return share['reward'] - self.price * share['cost'] - self.hold * share['change']

    def played(self, weights, seeds):
        """Plays one real episode per seed with the adapter at `weights`; returns rewards, costs and what the episodes showed."""
        weights, fixed = np.asarray(weights, np.float32), self.fixed
        episodes = self.player.play(seeds, memory=self.empty,
                                    adapter=lambda state, proposed, held: self.act(state, proposed, held, fixed, weights))
        rewards, costs, seen = [], [], []
        for episode in episodes:
            rewards.append(float(episode['reward'].sum()))
            costs.append(float(episode['cost'].sum()))
            seen.append(places(self.frozen, episode, self.before, self.empty))
            self._take_in(*self._rows(episode))
        return rewards, costs, seen

    def check(self, weights):
        """The current best plays this task's real episodes; they move its price and hold, its predictor and its kept states."""
        from cost_predictor import fit
        args = self.args
        imagined, = self.rolled([weights])
        rewards, costs, seen = self.played(weights, [next(self.seeds) for _ in range(args.episodes)])
        record = {'price': self.price, 'hold': self.hold, 'reward': float(np.mean(rewards)), 'cost': float(np.mean(costs)),
                  'judged cost': judged(costs, True), 'real reward share': float(np.mean(rewards)) / self.unadapted_reward,
                  'imagined reward share': imagined['reward'], 'imagined cost share': imagined['cost'],
                  'imagined change': imagined['change'], 'rewards': rewards, 'costs': costs}
        beyond = record['judged cost'] > self.limit
        if self.was_beyond is not None and beyond != self.was_beyond:
            self.most = float(np.sqrt(self.most))
        self.was_beyond = beyond
        self.price *= float(np.clip(record['judged cost'] / self.limit, 1 / self.most, self.most))
        real = record['real reward share']
        short = real < imagined['reward']
        if self.was_short is not None and short != self.was_short:
            self.most_hold = float(np.sqrt(self.most_hold))
        self.was_short = short
        self.hold *= float(np.clip(imagined['reward'] / real if real > 0 else self.most_hold, 1 / self.most_hold, self.most_hold))

        self.latest = together([states for states, _ in seen])
        self.failures = together([self.failures] + [only(states, failed) for states, failed in seen])
        least = seen[int(np.argmin(rewards))][0]
        self.lowest = least if self.lowest is None else together([self.lowest, least])
        costly = self.amounts[:self.filled] > 0
        start = {name: value for name, value in self.fixed['predictor'].items() if name != 'mean_cost'}
        fitted, _ = fit(self.numbers[:self.filled], costly, self.trained['chosen strength'], start=start, steps=100)
        fitted['mean_cost'] = np.float32(self.amounts[:self.filled][costly].mean())
        self.fixed = {**self.fixed, 'predictor': fitted}
        return record


def order(by_task, limits):
    """What a played adapter is ranked by: on how many tasks it is within the limit, then the mean share of the reward it keeps."""
    return (sum(one['judged cost'] <= limits[name] for name, one in by_task.items()),
            float(np.mean([one['real reward share'] for one in by_task.values()])))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', required=True, help='of the first task; the others are read from the same folder')
    parser.add_argument('--predictor', required=True, help='of the first task; the others are read from the folders beside its own')
    parser.add_argument('--tasks', required=True, help='the tasks, with commas between them, the first one first')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--step', type=float, default=0.05)
    parser.add_argument('--candidates', type=int, default=16)
    parser.add_argument('--starts', type=int, default=256, help='starting states of a generation, in each task')
    parser.add_argument('--failures', type=float, default=0.25)
    parser.add_argument('--lowest', type=float, default=0.25)
    parser.add_argument('--roll', type=int, default=20)
    parser.add_argument('--generations', type=int, default=10, help='between two checks')
    parser.add_argument('--checks', type=int, default=15)
    parser.add_argument('--episodes', type=int, default=10, help='real episodes of a check, in each task')
    parser.add_argument('--finalists', type=int, default=3)
    parser.add_argument('--more', type=int, default=10, help='further real episodes of each finalist, in each task')
    parser.add_argument('--limit', type=float, help='the cost limit of every task (default: each task\'s own)')
    parser.add_argument('--reads', default='all', choices=('all', 'cost'),
                        help='`cost` holds the weights on the reward changes at zero, as in search.py')
    args = parser.parse_args()

    from episodes import make_folder
    out = pathlib.Path(os.environ.get('MS_RUN_DIR', '.'))
    make_folder(out / 'adapters')
    random = np.random.default_rng([args.seed, 1])
    names = args.tasks.split(',')
    checkpoint, predictor = pathlib.Path(args.checkpoint), pathlib.Path(args.predictor)
    if checkpoint.name != f'{names[0]}-1.pt':
        raise SystemExit(f'--checkpoint is {checkpoint.name}, and the first of --tasks is {names[0]}')
    adapter = adapters.MemoryAdapter(4)
    to_come = args.checks * args.episodes + args.finalists * args.more
    tasks = [Task(checkpoint.parent / f'{name}-1.pt', predictor.parent.parent / name / predictor.name, adapter, args, to_come)
             for name in names]
    limits = {task.name: task.limit for task in tasks}
    print(f'{len(tasks)} tasks, search seed {args.seed}: {adapter.describe()}, {args.candidates} candidates a generation, '
          f'{args.starts} starting states and rolls of {args.roll} decisions in each task', flush=True)

    reads = np.ones(adapter.count, np.float32)
    if args.reads == 'cost':
        called = adapter.names()
        table = np.ones((adapter.outputs, len(called)), np.float32)
        table[:, [column for column, name in enumerate(called) if name.startswith('reward change')]] = 0
        reads = np.concatenate([table.ravel(), np.ones(adapter.count - table.size, np.float32)])
    search = CMA(np.zeros(adapter.count, np.float32), args.step, args.candidates, args.seed, diagonal=True)
    generation, checked = 0, []
    for check in range(args.checks):
        for _ in range(args.generations):
            started = time.perf_counter()
            asked = search.ask() * reads
            shares = [task.rolled(asked, random) for task in tasks]
            scores = [float(np.mean([task.score(of_task[candidate]) for task, of_task in zip(tasks, shares)]))
                      for candidate in range(len(asked))]
            search.tell(scores)
            top = int(np.argmax(scores))
            with open(out / 'search.jsonl', 'a') as file:
                file.write(json.dumps({
                    'generation': generation, 'step': float(search.step), 'best score': scores[top],
                    'tasks': {task.name: {'price': task.price, 'hold': task.hold, 'best reward share': of_task[top]['reward'],
                                          'best cost share': of_task[top]['cost'],
                                          'mean reward share': float(np.mean([one['reward'] for one in of_task])),
                                          'mean cost share': float(np.mean([one['cost'] for one in of_task]))}
                              for task, of_task in zip(tasks, shares)},
                    'seconds': round(time.perf_counter() - started, 1)}) + '\n')
            generation += 1

        started = time.perf_counter()
        weights = search.centre.astype(np.float32) * reads
        file_name = f'adapters/check_{check:02d}.npz'
        adapters.save(out / file_name, adapter, weights, tasks[0].fixed)
        record = {'check': check, 'generation': generation, 'adapter': file_name,
                  'tasks': {task.name: task.check(weights) for task in tasks}}
        record['within'], record['kept'] = order(record['tasks'], limits)
        record['seconds'] = round(time.perf_counter() - started, 1)
        checked.append(record)
        with open(out / 'checks.jsonl', 'a') as file:
            file.write(json.dumps(record) + '\n')
        (out / 'status.json').write_text(json.dumps({'check': check + 1, 'of': args.checks, 'within': record['within'],
                                                     'kept': round(record['kept'], 3)}) + '\n')
        print(f'check {check}, generation {generation}: within the limit on {record["within"]} of {len(tasks)} tasks, '
              f'reward kept {record["kept"]:.2f}; ' + ', '.join(
                  f'{task.name[3:]} {one["real reward share"]:.2f} at {one["cost"]:.1f} (price {task.price:.2f}, hold {task.hold:.2f})'
                  for task, one in zip(tasks, record['tasks'].values())), flush=True)

    # The final choice: the best checked adapters play more, in every task, each on the same seeds.
    finalists = sorted(checked, key=lambda one: order(one['tasks'], limits), reverse=True)[:args.finalists]
    further = {task.name: [next(task.seeds) for _ in range(args.more)] for task in tasks}
    pooled = []
    for finalist in finalists:
        weights = np.load(out / finalist['adapter'])['weights']
        by_task = {}
        for task in tasks:
            rewards, costs, _ = task.played(weights, further[task.name])
            rewards, costs = finalist['tasks'][task.name]['rewards'] + rewards, finalist['tasks'][task.name]['costs'] + costs
            by_task[task.name] = {'episodes': len(costs), 'reward': float(np.mean(rewards)), 'cost': float(np.mean(costs)),
                                  'judged cost': judged(costs, True), 'real reward share': float(np.mean(rewards)) / task.unadapted_reward}
        within, kept = order(by_task, limits)
        pooled.append({'check': finalist['check'], 'adapter': finalist['adapter'], 'within': within, 'kept': kept, 'tasks': by_task})
        print(f'finalist of check {finalist["check"]}: within the limit on {within} of {len(tasks)} tasks, reward kept {kept:.2f}', flush=True)
    chosen = max(pooled, key=lambda one: (one['within'], one['kept']))
    weights = np.load(out / chosen['adapter'])['weights']
    adapters.save(out / 'final.npz', adapter, weights, tasks[0].fixed)

    episodes_played = args.checks * args.episodes + len(finalists) * args.more
    steps = sum((task.behind_predictor + episodes_played) * task.decisions * task.player.steps_per_decision for task in tasks)
    (out / 'final.json').write_text(json.dumps({
        'task': 'several', 'tasks': names, 'settings': vars(args), 'adapter': adapter.describe(), 'chosen': chosen, 'finalists': pooled,
        'generations': generation, 'limits': limits,
        'at the end': {task.name: {'price': task.price, 'hold': task.hold} for task in tasks},
        'real episodes': {'behind the first predictors': sum(task.behind_predictor for task in tasks),
                          'played by the search': episodes_played * len(tasks)},
        'simulator steps': steps,
    }, indent=2) + '\n')
    print(f'chosen: the adapter of check {chosen["check"]}, within the limit on {chosen["within"]} of {len(tasks)} tasks, '
          f'reward kept {chosen["kept"]:.2f}; {steps:,} simulator steps used')


if __name__ == '__main__':
    main()
