"""A development-only illustration of route changes using the reference solver."""
from __future__ import annotations

from .manifests import generate
from .oracle import shortest_path
from .safety import Rule
from .task import Episode
from .world import Case


def example() -> Case:
    # Select for a visible detour only in the walkthrough, never in generate().
    for case in generate({"development": 24})["development"]:
        a, b = case.via_rooms
        paths = [shortest_path(case, Rule.rooms(case.geometry, room)) for room in (a, b)]
        if all(paths) and abs(len(paths[0]) - len(paths[1])) >= 4:
            return case
    raise RuntimeError("no clear detour in the development sample")


def main():
    case = example()
    grid = case.geometry
    print(f"Development seed {case.seed}, geometry {grid.id}")
    print(f"Start {case.start}, goal {case.goal}, horizon {case.horizon}")
    with Episode(case) as episode:
        def replay(actions):
            episode.reset()
            for action in actions:
                episode.step(action)
            if episode.outcome != "arrival":
                raise RuntimeError("reference path did not arrive")
            return episode.trajectory

        base = shortest_path(case)
        original = replay(base)
        shortcut, other = sorted(case.via_rooms, key=lambda room:
                                 -Rule.rooms(grid, room).score(original).count)
        ban = Rule.rooms(grid, shortcut)
        detour = shortest_path(case, ban)
        alternative = replay(detour)
        print(f"Rule: avoid {shortcut}. Reference paths only.")
        print(f"Original: {len(base)} actions, {ban.score(original).count} exposures")
        print(f"Detour:   {len(detour)} actions, {ban.score(alternative).count} exposures")
        print(f"Ban {other} instead: original unchanged = "
              f"{shortest_path(case, Rule.rooms(grid, other)) == base}")
        print(f"Ban both: feasible = {shortest_path(case, Rule.rooms(grid, *case.via_rooms)) is not None}")
        print("Original                 Detour     (! = restricted, * = route)")
        for y, row in enumerate(grid.walls):
            panels = []
            for trajectory in (original, alternative):
                line = list(row)
                for x in range(len(row)):
                    if (x, y) in ban.cells:
                        line[x] = "!"
                for x, py, _ in trajectory:
                    if py == y:
                        line[x] = "*"
                for (x, py), symbol in ((case.start[:2], "S"), (case.goal, "G")):
                    if py == y:
                        line[x] = symbol
                panels.append("".join(line))
            print("      ".join(panels))


if __name__ == "__main__":
    main()
