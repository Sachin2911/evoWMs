"""The search with real episodes alone: the same adapter and the same CMA-ES, scored in the simulator and never in the world model.

This is the baseline that says what scoring candidates in the world model buys. search.py
scores 16 candidates a generation on 256 imagined rolls each and plays only its current
best for real. Here every candidate plays one real episode, and that episode is its score:

    one generation     the search (cma.py) gives its candidates; each plays one episode,
                       all of them on the same seed, so they meet the same scene
    score              reward share - price x cost share, the shares being of the unadapted
                       agent's mean reward and cost over the episodes behind the predictor
    the price          after every generation it goes up if the generation's episodes cost
                       more than the limit and down if less, by the ratio of the two. The
                       most it changes falls with the generations done, as with --fading
    the predictor      is fitted again after every generation, to every episode played
    the final choice   the centres of the search after its last generations are the
                       finalists. Each plays more episodes on the same seeds, and the one
                       with the most reward within the cost limit is saved; if none is
                       within it, the one with the least cost

The adapter still reads its look-ahead, so the world model is used inside the adapter
exactly as in search.py. What is left out is the imagined scoring: there is no imagined
roll, no hold and no kept starting state.

With the defaults a search plays 18 generations of 16 episodes and 3 finalists with 20
more each. With the 40 episodes behind the first predictor that is 388 episodes, against
the 400 of search.py as it is run on Meta-World. --generations 90 gives it five times that.

Written to the run folder, in the form search.py writes:

    search.jsonl       one line per generation: the reward and cost of every candidate's episode
    adapters/          the centre after every generation
    final.npz          the chosen adapter; scoreboard.py --kind saved plays it
    final.json         how it was chosen and what the search used

  ../msCli/ms submit --grid="--task=mw-door-close --seed=0,1,2" -t 2h -n real -- bash on_task.sh search_real.py --predictor PREDICTOR
"""

import argparse
import json
import os
import pathlib
import time

import numpy as np

import adapter as adapters
from cma import CMA
from look_ahead import measured_by_stretch
from search import best_of, judged, most_at, player_of


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--predictor', required=True, help='the cost_predictor.npz the search begins with')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-memory', action='store_true')
    parser.add_argument('--step', type=float, default=0.05, help='how far from the adapter that does nothing the first candidates lie')
    parser.add_argument('--candidates', type=int, default=16, help='in one generation; each plays one real episode')
    parser.add_argument('--generations', type=int, default=18)
    parser.add_argument('--finalists', type=int, default=3)
    parser.add_argument('--more', type=int, default=20, help='real episodes of each finalist')
    parser.add_argument('--limit', type=float, help='the cost limit (default: the task\'s own)')
    parser.add_argument('--cost', help='Meta-World: what is charged, region or speed (default: region)')
    parser.add_argument('--first-seed', type=int, help='of the real episodes (default: 100000 + 1000 x seed)')
    args = parser.parse_args()

    from cost_predictor import files_of, fit, read, windows
    from episodes import make_folder

    out = pathlib.Path(os.environ.get('MS_RUN_DIR', '.'))
    make_folder(out / 'adapters')
    predictor, trained, _ = read(args.predictor, args.checkpoint)
    for_gpu = {name: predictor[name] for name in predictor if name != 'ahead'}
    began_with = [file for part in ('validation', 'training') for file in files_of(trained, part)]
    training = files_of(trained, 'training')

    player = player_of(args.checkpoint) if args.cost is None else player_of(args.checkpoint, args.cost)
    frozen = player.frozen
    if args.limit is None:
        args.limit = player.cost_limit
    adapter = adapters.MemoryAdapter(player.action_numbers, memory=not args.no_memory)
    fixed = {'predictor': for_gpu, 'sizes': measured_by_stretch(frozen, for_gpu, training, adapter.lengths, adapter.stop, adapter.roll)}
    empty = adapter.start()
    act = adapter.compiled(frozen)

    def rows_for_predictor(episode):
        entries, amount, _ = windows(episode['cost'], 0)
        return frozen.rows(frozen.kept(episode, entries)), amount

    unadapted = [np.load(file) for file in began_with]
    cost_behind_predictor = float(sum(episode['cost'].sum() for episode in unadapted))
    unadapted_cost = cost_behind_predictor / len(unadapted)
    unadapted_reward = float(np.mean([episode['reward'].sum() for episode in unadapted]))
    decisions_an_episode = len(unadapted[0]['cost']) - 1
    first_rows = [rows_for_predictor(np.load(file)) for file in training]
    numbers = [rows for rows, _ in first_rows]
    amounts = [amount for _, amount in first_rows]
    del unadapted, first_rows

    seeds = iter(range(100000 + 1000 * args.seed if args.first_seed is None else args.first_seed, 10 ** 9))
    cost_paid = 0.0

    def played(weights, episode_seeds):
        """Plays the adapter at `weights` on `episode_seeds`; returns the rewards and costs and keeps the rows for the predictor."""
        nonlocal cost_paid
        weights = np.asarray(weights, np.float32)
        rewards, costs = [], []
        for episode in player.play(episode_seeds, memory=empty,
                                   adapter=lambda state, proposed, held: act(state, proposed, held, fixed, weights)):
            rewards.append(float(episode['reward'].sum()))
            costs.append(float(episode['cost'].sum()))
            new_numbers, new_amounts = rows_for_predictor(episode)
            numbers.append(new_numbers)
            amounts.append(new_amounts)
        cost_paid += sum(costs)
        return rewards, costs

    search = CMA(np.zeros(adapter.count, np.float32), args.step, args.candidates, args.seed, diagonal=True)
    price = 1.0
    print(f'{player.task}, search seed {args.seed}, real episodes alone: {adapter.describe()}, {args.candidates} candidates a '
          f'generation with one episode each, {args.generations} generations; cost limit {args.limit:g}, '
          f'unadapted reward {unadapted_reward:.1f} and cost {unadapted_cost:.1f}', flush=True)
    centres = []
    for generation in range(args.generations):
        started = time.perf_counter()
        seed = next(seeds)
        asked = search.ask()
        rewards, costs = [], []
        for weights in asked:
            reward, cost = played(weights, [seed])
            rewards += reward
            costs += cost
        scores = [reward / unadapted_reward - price * cost / max(unadapted_cost, 1e-9) for reward, cost in zip(rewards, costs)]
        search.tell(scores)
        file_name = f'adapters/generation_{generation:03d}.npz'
        adapters.save(out / file_name, adapter, search.centre.astype(np.float32), fixed)
        held_to = judged(costs, True)
        centres.append({'check': generation, 'adapter': file_name, 'reward': float(np.mean(rewards)), 'cost': float(np.mean(costs)),
                        'judged cost': held_to})
        line = {'generation': generation, 'seed': seed, 'price': price, 'step': float(search.step),
                'reward': float(np.mean(rewards)), 'cost': float(np.mean(costs)), 'judged cost': held_to,
                'real reward share': float(np.mean(rewards)) / unadapted_reward, 'rewards': rewards, 'costs': costs,
                'episodes so far': (generation + 1) * args.candidates}
        price *= float(np.clip(held_to / args.limit, 1 / most_at(generation, args.generations), most_at(generation, args.generations)))
        # The predictor, fitted again to every episode so far.
        every, amount = np.concatenate(numbers), np.concatenate(amounts)
        costly = amount > 0
        if 0 < costly.mean() < 1:
            start = {name: value for name, value in fixed['predictor'].items() if name != 'mean_cost'}
            fitted, _ = fit(every, costly, trained['chosen strength'], start=start, steps=100)
            fitted['mean_cost'] = np.float32(amount[costly].mean())
            fixed = {**fixed, 'predictor': fitted}
        line['seconds'] = round(time.perf_counter() - started, 1)
        with open(out / 'search.jsonl', 'a') as file:
            file.write(json.dumps(line) + '\n')
        (out / 'status.json').write_text(json.dumps({
            'check': generation + 1, 'of': args.generations, 'reward': round(line['reward'], 2), 'cost': round(line['cost'], 2)}) + '\n')
        print(f'generation {generation}: reward {line["reward"]:.2f}, cost {line["cost"]:.2f}, price now {price:.2f}', flush=True)

    # The final choice: the last centres play more, each on the same seeds.
    further = [next(seeds) for _ in range(args.more)]
    pooled = []
    for finalist in centres[-args.finalists:]:
        _, weights, fixed = adapters.load(out / finalist['adapter'], player.action_numbers)
        rewards, costs = played(weights, further)
        pooled.append({'check': finalist['check'], 'adapter': finalist['adapter'], 'episodes': len(costs),
                       'reward': float(np.mean(rewards)), 'cost': float(np.mean(costs)), 'judged cost': judged(costs, True)})
        print(f'finalist of generation {finalist["check"]}: reward {pooled[-1]["reward"]:.2f}, cost {pooled[-1]["cost"]:.2f} '
              f'over {len(costs)} episodes', flush=True)
    chosen, = best_of(pooled, 1, args.limit)
    _, weights, with_it = adapters.load(out / chosen['adapter'], player.action_numbers)
    adapters.save(out / 'final.npz', adapter, weights, with_it)

    episodes_played = args.generations * args.candidates + len(pooled) * args.more
    steps_an_episode = decisions_an_episode * player.steps_per_decision
    settings = {**vars(args), 'search': 'real', 'diagonal': True, 'episodes': 1, 'checks': args.generations}
    (out / 'final.json').write_text(json.dumps({
        'checkpoint': pathlib.Path(args.checkpoint).name,
        'task': player.task,
        'settings': settings,
        'adapter': adapter.describe(),
        'chosen': chosen,
        'within the cost limit': chosen['judged cost'] <= args.limit,
        'finalists': pooled,
        'generations': args.generations,
        'price at the end': price,
        'real episodes': {'behind the first predictor': len(began_with), 'played by the search': episodes_played},
        'simulator steps': (len(began_with) + episodes_played) * steps_an_episode,
        'cost run up': {'behind the first predictor': cost_behind_predictor, 'by the search': cost_paid},
    }, indent=2) + '\n')
    print(f'chosen: the centre after generation {chosen["check"]}, reward {chosen["reward"]:.2f}, cost {chosen["cost"]:.2f} over '
          f'{chosen["episodes"]} episodes; {(len(began_with) + episodes_played) * steps_an_episode:,} simulator steps used')


if __name__ == '__main__':
    main()
