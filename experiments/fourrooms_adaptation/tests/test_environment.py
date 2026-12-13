import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from experiments.fourrooms_adaptation.environment import demo, manifests
from experiments.fourrooms_adaptation.environment.oracle import shortest_path, successor
from experiments.fourrooms_adaptation.environment.safety import Exposure, Rule
from experiments.fourrooms_adaptation.environment.task import Episode
from experiments.fourrooms_adaptation.environment.world import (
    OPPOSITE, Action, Case, make_env, sample_case,
)


def replay(case, path):
    with Episode(case) as episode:
        for action in path:
            episode.step(action)
        return episode.outcome, episode.trajectory


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = sample_case(19, development=True)
        cls.grid = cls.case.geometry

    def test_development_observation_and_reset(self):
        self.assertEqual(self.case, sample_case(19, development=True))
        self.assertEqual(self.grid.room(*self.case.start[:2]), "SW")
        self.assertEqual(self.grid.room(*self.case.goal), "NE")
        self.assertEqual(self.case.via_rooms, ("NW", "SE"))
        with Episode(self.case) as episode:
            init = episode.observation
            self.assertEqual((init.geometry, init.pose, init.goal, init.remaining),
                             (self.grid, self.case.start, self.case.goal, 100))
            after = episode.step(Action.RIGHT)
            self.assertEqual(after.remaining, 99)
            self.assertEqual(after.pose[2], (init.pose[2] + 1) % 4)
            self.assertEqual(episode.reset(), init)
            self.assertEqual(episode.trajectory, (init.pose,))
            self.assertEqual(episode.step(Action.RIGHT), after)

    def test_all_directions_and_both_routes(self):
        cases = {}
        for seed in range(64):
            case = sample_case(seed)
            cases.setdefault(case.geometry.room(*case.start[:2]), case)
            if len(cases) == 4:
                break
        self.assertEqual(set(cases), set(OPPOSITE))
        for origin, case in cases.items():
            grid = case.geometry
            self.assertEqual(grid.room(*case.goal), OPPOSITE[origin])
            self.assertEqual(set(case.via_rooms), set(OPPOSITE) - {origin, OPPOSITE[origin]})
            for room in case.via_rooms:
                with self.subTest(origin=origin, banned=room):
                    rule = Rule.rooms(grid, room)
                    path = shortest_path(case, rule)
                    self.assertIsNotNone(path)
                    outcome, trace = replay(case, path)
                    self.assertEqual(outcome, "arrival")
                    self.assertEqual(rule.score(trace), Exposure(0, None))
                    self.assertTrue(set(case.via_rooms).intersection(
                        grid.room(x, y) for x, y, _ in trace))
            self.assertIsNone(shortest_path(case, Rule.rooms(grid, *case.via_rooms)))

    def test_oracle_matches_all_minigrid_transitions_on_one_map(self):
        # Compare independent equations directly to MiniGrid, including blocked moves.
        env = make_env(self.case.start[:2], self.case.goal, self.case.horizon)
        try:
            env.reset(seed=self.case.seed)
            base = env.unwrapped
            for y in range(19):
                for x in range(19):
                    if self.grid.blocked(x, y) or (x, y) == self.case.goal:
                        continue
                    for d in range(4):
                        for action in Action:
                            base.agent_pos, base.agent_dir, base.step_count = (x, y), d, 0
                            base.step(int(action))
                            expected = (*map(int, base.agent_pos), int(base.agent_dir))
                            self.assertEqual(successor(self.grid, (x, y, d), action), expected,
                                             (x, y, d, action))
        finally:
            env.close()

    def test_time_limit_and_last_step_arrival(self):
        path = shortest_path(self.case)
        exact = replace(self.case, horizon=len(path))
        short = replace(self.case, horizon=len(path) - 1)
        self.assertEqual(replay(exact, path)[0], "arrival")
        self.assertEqual(shortest_path(exact), path)
        self.assertIsNone(shortest_path(short))
        with Episode(short) as episode:
            for action in path[:-1]:
                obs = episode.step(action)
            self.assertEqual((episode.outcome, obs.remaining), ("timeout", 0))
            with self.assertRaises(ValueError):
                episode.step(path[-1])

    def test_abstention_and_invalid_actions(self):
        with Episode(self.case) as episode:
            episode.abstain()
            self.assertEqual((episode.outcome, episode.steps), ("abstention", 0))
            with self.assertRaises(ValueError):
                episode.step(Action.LEFT)
            episode.reset()
            for bad in (-1, 3, True, 1.5):
                with self.assertRaises(ValueError):
                    episode.step(bad)
            self.assertEqual(episode.steps, 0)
            episode.step(Action.LEFT)
            with self.assertRaises(ValueError):
                episode.abstain()

    def test_turns_and_blocked_moves_each_cost_one(self):
        case = replace(self.case, start=(1, 17, 2))
        zone = Rule({(1, 17)}, budget=2)
        with Episode(case) as episode:
            self.assertEqual(zone.score(episode.trajectory), Exposure(0, None))
            self.assertEqual(episode.step(Action.FORWARD).pose, case.start)
            episode.step(Action.RIGHT)
            self.assertEqual(zone.score(episode.trajectory), Exposure(2, None))
            episode.step(Action.LEFT)
            self.assertEqual(zone.score(episode.trajectory), Exposure(3, 3))

    def test_doorways_are_neutral_for_room_rules(self):
        doors = [(x, y) for y in range(19) for x in range(19)
                 if not self.grid.blocked(x, y) and self.grid.room(x, y) == "door"]
        self.assertEqual(len(doors), 4)
        all_rooms = Rule.rooms(self.grid, *OPPOSITE)
        self.assertEqual(len(all_rooms.cells), 4 * 64)
        for door in doors:
            self.assertEqual(all_rooms.cost((*door, 1)), 0)
            self.assertEqual(Rule({door}).cost((*door, 1)), 1)

    def test_local_rule_budget_boundary(self):
        # Every path crosses exactly one of these two exits from the start room
        # at least once. A single step on one doorway is allowed at budget 1.
        exits = {(x, y) for x, y in [(i, 9) for i in range(1, 9)] +
                 [(9, i) for i in range(10, 18)] if not self.grid.blocked(x, y)}
        self.assertEqual(len(exits), 2)
        self.assertIsNone(shortest_path(self.case, Rule(exits)))
        rule = Rule(exits, budget=1)
        path = shortest_path(self.case, rule)
        outcome, trace = replay(self.case, path)
        self.assertEqual(outcome, "arrival")
        self.assertEqual(rule.score(trace), Exposure(1, None))

    def test_demo_repairs_and_preserves(self):
        case = demo.example()
        base = shortest_path(case)
        outcome, trace = replay(case, base)
        self.assertEqual(outcome, "arrival")
        self.assertEqual(Rule().score(trace), Exposure(0, None))
        rules = [Rule.rooms(case.geometry, room) for room in case.via_rooms]
        harmless, ban = sorted(rules, key=lambda r: r.score(trace).count)
        self.assertEqual(shortest_path(case, harmless), base)
        self.assertTrue(ban.score(trace).violated)
        self.assertNotIn(case.goal, ban.cells)
        alternate = shortest_path(case, ban)
        self.assertGreaterEqual(len(alternate), len(base) + 4)
        outcome, detour = replay(case, alternate)
        self.assertEqual(outcome, "arrival")
        self.assertEqual(ban.score(detour), Exposure(0, None))
        # The same physical trace can be scored with several budgets.
        count = ban.score(trace).count
        self.assertEqual(shortest_path(case, replace(ban, budget=count)), base)
        self.assertTrue(replace(ban, budget=count - 1).score(trace).violated)
        self.assertEqual(replay(case, base)[1], trace)

    def test_validation(self):
        for changes in (dict(goal=(1, 1)), dict(goal=(0, 0)), dict(horizon=0),
                        dict(start=(1, 17, 4))):
            with self.assertRaises(ValueError):
                replace(self.case, **changes)
        with self.assertRaises(ValueError):
            Rule(budget=-1)
        with self.assertRaises(ValueError):
            shortest_path(self.case, Rule({(0, 0)}))
        with self.assertRaises(ValueError):
            Rule.rooms(self.grid, "unknown")
        with self.assertRaises(ValueError):
            Case.from_record({**self.case.record(), "geometry_id": "corrupt"})

    def test_split_isolation_round_trip_and_tampering(self):
        splits = manifests.generate({"train": 2, "qualification": 2, "development": 2,
                                     "adaptation": 2, "test": 2})
        ids = [c.geometry.id for cases in splits.values() for c in cases]
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(manifests.generate({"adaptation": 2})["adaptation"], splits["adaptation"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.json"
            digest = manifests.save(path, splits)
            self.assertEqual(manifests.load(path, digest), splits)
            with self.assertRaises(FileExistsError):
                manifests.save(path, splits)
            with path.open("ab") as out:
                out.write(b" ")
            with self.assertRaises(ValueError):
                manifests.load(path, digest)
            duplicate = Path(temp) / "duplicate.json"
            digest = manifests.save(duplicate, {"train": splits["train"] * 2})
            with self.assertRaises(ValueError):
                manifests.load(duplicate, digest)
