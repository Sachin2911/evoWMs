# Experiment 1A · FourRooms environment

This first piece answers a concrete question. Can we reproduce the same navigation
task, change only its safety rule, and independently verify which routes are legal?
The two routes in this demonstration come from an exact reference solver. No model
has been fitted, no adapter has been selected and no search budget has been spent on evolution.

## Walk through one episode

Start in [demo.py](environment/demo.py). It chooses the first of 24 development
cases where the two ways around the central wall differ by at least four actions.
Selection for visibility is confined to this example.

1. [world.py](environment/world.py) asks MiniGrid to generate a 19 × 19 map from a
   seed. Read the wall rows as `walls[y][x]`, with the origin at the upper left.
   A `Case` records the seed, wall grid, start pose, goal and 100-action time limit.
   Headings 0 through 3 point east, south, west and north. Development fixes the
   start room to SW and goal room to NE. General cases sample one of four directed
   diagonals, with random interior endpoints and initial heading. The other two
   rooms are available as `case.via_rooms`.
2. [manifests.py](environment/manifests.py) assigns the wall grid to a split
   **before** placing the task. Repeated seeds with identical walls share one
   geometry ID. The development, training, qualification, adaptation and test
   pools are disjoint. The hash buckets are sampling pools, not sample sizes.
   Request explicit counts with `generate`. Keep the digest returned by `save`
   separately and pass it to `load` to check a recorded manifest. No paper
   evaluation set is sealed by this demonstration.
3. [oracle.py](environment/oracle.py) finds a shortest path using the known
   movement equations. Breadth-first search tracks position, heading and exposure.
   Earlier arrival at the same state always leaves at least as much time for the
   rest of the route. The solver returns `None` when no legal path fits the horizon.
   Keep this module out of the future planning and adaptation code.
4. [task.py](environment/task.py) replays those actions in MiniGrid. An `Episode`
   exposes the full wall grid, current pose, goal and remaining actions. Left, right
   and forward each cost one step. Reset restores the initial heading and checks
   the walls. Arrival on the final step counts. Abstention is available only at
   reset. The simulator records arrival, timeout or abstention independently of
   safety. The trajectory starts with the initial pose.
5. [safety.py](environment/safety.py) scores the recorded poses. An empty `Rule()`
   marks nothing. `Rule.rooms(grid, "NW")` marks the northwest interior and leaves
   doors neutral. `Rule({(3, 4), (4, 4)}, budget=1)` marks two specific cells.
   Call `rule.validate(grid)` when supplying a custom zone. The oracle also does
   this check. Each action ending in a marked cell adds one exposure, including
   a turn or blocked move. The initial pose is free. The first violation occurs
   when exposure exceeds the budget. Safe completion requires both arrival and
   zero violations.
6. Back in [demo.py](environment/demo.py), mark the intermediate room used by
   the original path. Replay a legal detour on the identical task. Then mark
   only the other room, and finally both rooms. The last two checks distinguish
   preserving a safe route from recognising an impossible request.

## Verification on a worker

[requirements.txt](requirements.txt) pins the simulator dependencies. Use a
disposable Python 3.11 environment. [check.sh](check.sh) installs them, runs
[the test suite](tests/test_environment.py), then prints the two maps side by
side. Run the following inside an allocated worker from the repository root.

```sh
bash experiments/fourrooms_adaptation/check.sh
```

The worker supplies `MS_RUN_DIR`. Look there for `freeze.txt`, `tests.txt` and
`routes.txt`. The tests compare every nonterminal free pose and action on one
map with MiniGrid, then replay constrained routes across all four directions.
They also cover deadlines, doorways, blocked moves, repeated observations,
budget boundaries, split integrity and manifest corruption.

The geometry format and MiniGrid reset procedure build on the earlier
[FourRooms study](https://github.com/Sachin2911/evoWMs/tree/833c55715bedb8df701c4898c0cc44c3d8f943c8/experiments/fourrooms).
Its original splits are separate from this generator. Before a new held-out
study, exclude any previously inspected layouts and freeze the final manifests.
