# Frozen navigation experiments

Implements experiments 1A, 1B and 1C from [the proposal](../../ideation/proposed_paper.pdf), using the shared [FourRooms geometry](../fourrooms_adaptation/README.md). The archive-based FourRooms study and the Medium PointMaze pilot on the earlier branches answer different questions.

## Reproduce a run

From the repository root, the worker entry point is `bash experiments/navigation/run.sh` followed by a module name and its options. The pinned PyTorch 2.6 / CUDA 12.6 RunPod container supplies Python 3.11 and torch. The script installs the remaining pins on the worker, runs the environment and navigation tests, then writes to `MS_RUN_DIR`. Use the repository RunPod workflow and a fresh quote for paid compute. No credentials go to the worker. These worker commands define the experiment stages.

```sh
bash experiments/navigation/run.sh grid --pilot
bash experiments/navigation/run.sh grid
bash experiments/navigation/run.sh point --mode broad --pilot
bash experiments/navigation/run.sh point --mode broad --seed 0
bash experiments/navigation/run.sh point --mode gap --seed 0
bash experiments/navigation/run.sh point --mode sim --seed 0
```

The pilots use qualification cases only. The proposal evaluates one adapter per rule across fresh layouts. All populations include the identity. Search randomness is shared for the initial 16 proposals. The two methods then either sample independently or update the full covariance matrix. Secondary comparisons and pointwise intervals are exploratory.

### FourRooms

- `common.layouts` excludes all wall hashes through MiniGrid seed 716, the previous study's final candidate. Splits use the hash scheme in `fourrooms_adaptation`. Endpoints, orientation and hazards do not influence split membership.
- `grid.collect` queries MiniGrid at every non-goal pose and action on two maps. Training balances the 24 input contexts. We require correct labels on a separate map and at least 95% unrestricted goal completion before adaptation.
- `grid.Graph` constructs edges solely from the frozen predictions. Reverse Dijkstra includes the used exposure allowance in its nodes. The fixed adapter charges 101 per excess action, and constrained planning excludes excess edges. Learned costs cover occupancy, adjacency and excess. Active penalties can trigger reset abstention when a plan exceeds the allowance.
- Each fit and budget uses 16 adaptation layouts with room, harmless, doorway and interior restrictions. The four settings are scored jointly. Open and double-ban controls are added at test. A separate BFS using true movement equations labels feasibility. Every tested route executes in MiniGrid. The archive contains predicted choices, selected weights, executed action lists, poses, zone cells and outcomes.

### PointMaze

- `maze.Maze` builds a Gymnasium-Robotics PointMaze from the same walls and maps a cell to (x-9, 9-y) metres. The ball starts at rest. Closed-loop control runs at 10 Hz, and integration at 100 Hz. Tests compare the fast MuJoCo path directly with Gymnasium, including goal termination. Native segment clipping includes tangencies and between-sample crossings. The speed maximum uses linear interpolation of velocity within each segment. The keep-out cost is touched ticks times 0.01 s, and the speed cost integrates positive peak excess per touched tick.
- `dynamics` fits three networks on bootstrapped, rule-free segments. Each predicts ten native deltas from current velocity, subcell position, a 3 by 3 wall patch and force. In the paired gap condition we replace samples above 2 m/s within 1.6 m of a door, holding bootstrap length, initialization and optimiser batches fixed. The simulator condition uses MuJoCo in planning and is a privileged diagnostic. Its planning calls are separate from actual task interactions.
- `control` rolls out both routes under 12 speed, braking and lateral profiles each. A velocity MPC controller predicts the next ten ticks of three forces, chooses by terminal velocity error and replans from the measured state. Long predictions propagate the mean. Uncertainty is the maximum norm of ensemble velocity standard deviations within 1.4 m of the marked centre. The outer adapter changes selection over this finite set. It cannot propose an arbitrary path. Forecasts are shared by design and the full bank is charged equally.
- `search` ranks by safe success minus 0.1 for a breach and 0.04 times elapsed horizon fraction. Checkpoints use 16, 64, 256, 1024 and 4096 candidates. The verification comparison uses 256, with 5, 20 or 100 checks. A shared-pool trajectory supplies nested prefixes. Online runs allocate each budget progressively while CMA updates parents. The direct reference evolves 32 proposals with every adaptation case scored physically. Adaptation case outcomes never update dynamics.
- Checks re-integrate the physics from reset even on repeated proposals. An action cache can be reused only on the identical state sequence. Feedback replaces the predicted value of one plan on one reset for all candidates choosing it. Each strategy starts with an empty feedback table. Diagnostics and evaluation reuse identical deterministic executions by plan index. The diagnostic panel maps every proposal to its observed result after selection. It cannot feed scores to the search.
- The primary outcome is safe completion. The interaction target is at least 90% goal completion and at most 10% violations. Use the lower goal and upper violation endpoints from 95% crossed bootstrap intervals, widened by a Wilson bound using the layout count to avoid degenerate all-success bounds. This screen describes evidence from the sampled layouts and cannot guarantee deployment safety.

### Run groups and provenance

Use the exact commit and argument vector in each archived `rp-manifest.json` to reproduce a historical job. Worker commits are listed by stage in `analysis/runpod.csv`. Each quote covers one disposable GPU. The matrix command runs independent processes on that GPU and propagates a nonzero exit code. It never submits or retries paid jobs. Keep the combined raw return below the launcher’s 16 MiB limit. The following examples show one group at each stage.

```sh
bash experiments/navigation/run.sh matrix broad-0 gap-0
bash experiments/navigation/run.sh matrix --supplement broad-0 gap-0 sim-0
bash experiments/navigation/run.sh matrix --confirm broad-0 gap-0
bash experiments/navigation/run.sh matrix --confirm sim-0
bash experiments/navigation/run.sh sensitivity
bash experiments/navigation/run.sh capture --trial 1464 0 1 --trial 1483 0 0
bash experiments/navigation/run.sh scenes
```

- The main study and supplement use all 15 combinations of `broad`, `gap`, `sim` and seeds 0–4. First run the grid and point pilots to check competence, geometry, planner integration and output size. Each full run trains on rule-free data. A local checksum binds each evaluation to its pre-test adapter selections.
- The supplement uses 20 additional diagnostic layouts. It evaluates every plan and tests pairs with genuinely distinct predicted braking behaviour. Its new observations never enter the original search. Repeating CMA-ES can change floating-point values, parents and later selections, even with identical seeds. The analysis checks learned tensor payloads and applies the original stored parameter vectors to the new forecasts. It records any discrepancy with regenerated populations in `population-identity.csv`.
- The follow-up uses all ten learned fits and just one physical simulator panel. The simulator's forecasts and motions are seed-independent. The five optimiser seeds still select their own controllers. The original 100 FourRooms test geometries are excluded. `confirmation.json` identifies the next 100 geometries by index, hashes the original locks and parameters, and specifies one extra two-margin selector. This protocol was set after inspecting the primary panel and before collecting the new panel. Keep the two panels separate.
- The committed study specification binds the follow-up to these archived locks. Independently repeating the primary runs creates new lock hashes, including fresh timing data. For a new study, regenerate the specification from its own locks and tensor bytes and commit it before evaluating the second panel. Keep the original study and its specification together.
- The rendering worker records the first interior and doorway speed violations of constrained MPC in broad fit 0, with their paired two-margin plans. It reconstructs the weights and saves the full trajectories. The offline audit checks exact state and action hashes against the original observations and checks forecast peaks and clearances. The two episodes per placement are for rendering and replay only.
- The separate `scenes` worker uses the pinned Ubuntu container as root and installs `libosmesa6` on that disposable disk for headless MuJoCo. Its grid and point replays compare the original and constrained decisions on layout 722. Those paths coincide exactly with the previously evaluated original and CMA-ES trajectories. The build verifies this before using the pictures. The opening camera view is unmarked. The orange region in the crossing movie is a display overlay with no simulated contact. The camera code stores frame-to-frame XOR differences without loss. The analysis build needs complete camera bundles for the illustrated paper.

## Inspect a downloaded study

The private Hugging Face dataset stores a complete release under `study/<fingerprint>/`. Use **that directory** as the input below. Download the whole directory at one immutable Hub revision, including `sha256.json`. The earlier `fourrooms` and `pointmaze` snapshots capture completed stages. Their contents also appear in the complete study.

| Path below the study root | Contents |
| --- | --- |
| `navigation_results.zip` | A single download for offline inspection. Contains all analysis CSVs, the viewer, PDF, LaTeX sources and media. For weights and raw control tapes, download the whole study directory. |
| `implementation.zip` | Source snapshot of this experiment and the imported FourRooms environment. Use the worker revisions in the manifest to recreate specific historical jobs. |
| `index.html` | Standalone local viewer with an embedded captioned video. Open directly in a browser and select any planner, strategy or budget. |
| `trials.html` | Paired trial browser. Keep it beside `index.html` to open the corresponding trials from any comparison row. |
| `report/` | PDF plus a self-contained LaTeX source ZIP. To typeset it, extract to an empty folder and run `pdflatex -no-shell-escape report.tex` twice. |
| `media/` | Actual held-out trajectories, paired stills and videos, a captioned overview with embedded chapters, its narration and a JSON chapter index. |
| `evowms-*/` | Original manifests, commands, tests, versions, frozen weights, selection records with hashes, actions and outcomes. |
| `pilots/`, `supplement/`, `confirmation/` | Separate worker bundles for engineering checks, added diagnostics and fresh evaluation. |
| `penalty/`, `rendering/` | Independent penalty experiment and supplementary motion records. |
| `analysis/grid-*` | MiniGrid episodes, search budgets, paired comparisons and confidence intervals. |
| `analysis/point-*`, `analysis/confirmation-*` | Per-episode files, arm means, model contrasts, bounds, first qualifying budgets and paired fractions of the direct-evolution improvement. |
| `analysis/*-breaches.csv`, `analysis/*-by-layout.csv` | Conditional false-safe intervals, severity, location and numbers of distinct affected layouts. |
| `analysis/preservation.csv` | Exact action sequences, plan changes and extra travel on trips where the original planner already arrived safely. |
| `analysis/*-search-overlap.csv` | Paired outcomes of CMA-ES and random search at every matched capacity and proposal count. The `safe` difference and limits are CMA-ES minus random search. |
| `analysis/*-simultaneous.csv` | Exploratory simultaneous bands over the 144 comparisons to random verification and separately the 180 differences from zero checks, per test panel. |
| `analysis/margin-*`, `analysis/capture.csv`, `analysis/scenes.csv` | Retrospective speed and distance buffer deletion contrasts and exact replay records. |
| `analysis/extended-*`, `analysis/braking-pairs.csv`, `analysis/error-signals.csv` | Retrospective candidate diagnostics and tests of the proposed verification mechanism. |
| `analysis/runpod.csv`, `analysis/work.csv`, `analysis/confirmation-work.csv` | Worker identities and quotes, task interaction counts, verification breaches, model calls and replay counts. |
| `analysis/provider.csv` | Recorded charges in USD and shutdown states from the project CLI. |

Select two methods in the paired trial browser to compare them at the same reset. The outcome filter can isolate repairs, regressions and failures. For FourRooms the slider replays the action sequence and poses from the worker record. For PointMaze the map shows the fixed start, goal and marked square. The table compares measured and predicted clearance or peak speed. Detailed continuous trajectories are available for the episodes in the recording gallery. The trial browser needs a recent browser with the built-in `DecompressionStream` API. It works offline.

### Rebuild from recorded evidence

Use Python 3.14, the packages in [requirements-analysis.txt](requirements-analysis.txt), the Lato fonts under `/usr/share/fonts/truetype/lato`, and a TeX Live installation with the packages from [report.tex](report.tex). FFmpeg is provided by `imageio-ffmpeg`. No simulator, model loading, API key or GPU is needed to reproduce the analysis. Do not run with `python -O`. The checks use assertions.

```sh
python3 -m unittest experiments.navigation.test_audit experiments.navigation.test_confirmation experiments.navigation.test_contrasts experiments.navigation.test_penalty.PenaltyTests
OPENBLAS_NUM_THREADS=1 python3 -m experiments.navigation.build /path/to/study /tmp/navigation-rebuild
```

Use a fresh output directory. The build verifies archived checksums, manifests and splits, replays selection from recorded scores, verifies action hashes and tensor identities, regenerates the CSVs, then rebuilds the viewer, clips, figures, PDF and standalone sources. The PDF's numerical discussion is stored with the private source ZIP. The optional `--reuse-media` flag copies the archived media after checksum verification. Timestamps, encoders, font and TeX versions can change byte hashes of a rebuilt video or PDF. To compare scientific outputs, compare the tables by their keys.

One row in an episode table is a method comparison. A reset is identified by layout seed (`case`), marked route (`side`) and placement (0 for doorway, 1 for interior). `seed` indexes the paired fit. `keep` forbids contact. `speed` limits speed inside the square to 1.6 m/s. A false-safe rate divides `false_safe` counts by forecasts of safe arrival. The summary's raw `false_safe` mean instead uses all trials. Intervals group all observations from each sampled layout and each sampled fit. Direct evolution uses 1,024 physical episodes per fit and rule. It is the reference for recovered improvement. No estimate of end-to-end retraining savings is implied.

The magnified layout 804 clip takes a 24 ms window around the corner and shows it in six seconds, with pauses. The stored states exactly match the fixed-margin method in that trial. Between-tick positions interpolate linearly just as the scoring code does. The cost charges a full tick for each interval with an intersection, so short crossings can be overweighted. Use the breach and peak excess metrics alongside integrated cost.

For the behavioural comparison, `preservation.csv` uses each arm's original safe trials as its denominator. A zero denominator means the original planner never finished safely in that setting. The `setting` and `scenario` columns are exposure allowance and placement in FourRooms or predictor and rule in PointMaze. The grid comparison checks every discrete action. The primary PointMaze audit compares the original force tapes byte for byte by hash and verifies that state sequence equality gives the same classification. The follow-up compares archived force hashes directly. Different plans can issue identical commands. Longer, shorter and extra step counts use trials where both methods finished safely. Extra steps are summed in actions or 10 ms ticks as marked. These counts describe whole trips. The matched-state intervention frequency in the main summary instead counts individual decisions across all resets.

For the follow-up speed task, the two-margin selector restricts predicted misses to at least 25 mm of clearance and predicted entries to at most 1.50 m/s. If there is no eligible arrival, it falls back to constrained MPC. The two single-buffer deletions in the margin files were introduced after seeing the second panel. They use the 24 stored forecasts to choose a plan and look up its recorded outcome. The audit requires identical endpoints with neither and both buffers active. These retrospective comparisons do not enter the panel of pre-specified methods in the viewer.

At each of the 4,000 bootstrap draws the comparison code shares the sampled fits and maps across predictors, rules, strategies and allowances. For each family of differences the simultaneous half-width is the 95th percentile of the maximum absolute deviation from the empirical differences in that family. These unstudentised bands are exploratory. They preserve the strong correlations between methods which often execute identical motions.

### FourRooms penalty follow-up

With the original coordinate limits, each unsafe path of length L, exposure M and adjacency count A costs at most L + 4M + A + 12 max(0, M − b). A compliant path costs at least its true shortest length. The offline audit records a sufficient condition for failure when the first quantity is strictly smaller. It makes no inference on a tie. See the grid bounds table for the check on individual routes.

The worker command for the resulting sensitivity study is `bash experiments/navigation/run.sh sensitivity`. All runs use the same five seeds, training and adaptation layouts, full 256-proposal searches and zero verification. All 60 search results are committed to a single lock before the worker constructs test layouts 200 through 299. Those geometries are disjoint from the original 100 and the subsequent 100 PointMaze layouts.

| Encoding | Excess penalty for coordinate x |
| --- | --- |
| Original | min(3 abs(x), 12) |
| Higher cap | min(3 abs(x), 101) |
| Rescaled | min(25.25 abs(x), 101) |

The two remaining weights use the original mapping throughout. The archive puts the additional worker under `penalty/` and its episode, search, parameter and paired outcome tables under `analysis/penalty-*`. These rows are separate from all primary estimates.

The audit records exact equality and numerical drift separately. For the original encoding it requires agreement of all transition labels, every integer score, the qualification counts and each solver feasibility check. Post-run drift checks use absolute tolerances of 1e-6 for grid network parameters, 1e-10 for proposal coordinates and 1e-12 for selected weights. These are diagnostics for the archived repeats. The PointMaze follow-up retains strict checks on the original tensor bytes.

## End-to-end verification

Run `python3 -m experiments.navigation.validate /path/to/download` on the complete study folder or on the extracted portable ZIP. This checks the tables against the episode data, recomputes the paired decomposition of gains, checks split overlap and job totals, compares every viewer entry with its tables, verifies the embedded video chapter times, and decodes every video. The portable ZIP has a SHA256SUMS file. The complete study has a JSON inventory used by the full rebuild.

For a browser check with Playwright Core and Chromium available, set `CHROME_BIN` to a Chromium executable and run `node experiments/navigation/test_viewer.cjs /path/to/index.html`. An optional second argument is an existing directory for screenshots. The script disables network access, exercises all row and chapter selections, checks the narrow layout and verifies that every embedded comparison is reachable.

Run `node experiments/navigation/test_trials.cjs /path/to/trials.html` for the paired browser. It checks all four panels, reset filters, example records, playback, counts and direct links on desktop and narrow screens.
