# FourRooms Experiment A

Can a frozen world-model planner adapt when an operator changes its safety constraint? In this study the agent receives the rule before its first action. Evolution prepares alternative route-cost functions ahead of deployment. The selector scores their predicted routes under the supplied rule and can abstain. See the [experiment plan](PLAN.md) and the [full results with paired intervals](study/analysis/results.md).

| Held-out comparison | Result |
| --- | --- |
| **A1 · Reverse the forbidden room** | Four evolved members safely completed both opposing rules on 92.7% of seed–layout pairs at 256 proposals. Matched random search reached 86.3%, the conditioned clone and fresh replanning each reached 100%, and the frozen base planner reached 0%. |
| **A2 · Change the exposure budget** | With an unseen budget of five actions ending in the northwest room, evolved and random archives reached the goal within budget on 98.7% and 96.0% of trials respectively. Both recorded zero overruns. Fresh replanning achieved 100%. |
| **Deployment cost** | At budget five, median decision time per episode was 5.89 ms for evolution, 6.81 ms for replanning and 1.48 ms for the clone. The isolated timers cover online decisions and graph construction for methods that build a graph. |

The benefit from mutation depended on the search budget. On A1, evolution trailed matched random search by 10.4 percentage points after 16 proposals, had an inconclusive 0.3-point lead after 64 and led by 6.4 points after 256 (95% crossed-bootstrap interval 1.6 to 12.0). The study measured the cost of training and deployment in fully observed, deterministic FourRooms. Establishing savings from avoiding large-model retraining would require a timed retraining baseline. [Search curves](study/analysis/a1-search.png) · [All paired differences](study/analysis/paired-differences.csv) · [Isolated timing](study/timing/latency.csv) · [Per-seed amortization](study/timing/amortization.csv)

In A2, developmental selection favoured a CCPO schedule that satisfied the mean budget at both endpoints and seldom reached the goal. Two longer-trained policies reached every permissive-budget goal during development. We registered a separate held-out test for both before starting scoring. At budget seven, the longer fixed-schedule policy averaged 5.86 units of exposure and exceeded the budget in 121 of 300 trials. The three action seeds per layout are repeated deployments of the same trained policy. [Development selection](reviews/pilot-adjudication.json) · [Secondary held-out results](study/ccpo-supplement/report.md) · [Budget curves for the main study](study/analysis/a2-budgets.png)

## Inspect the evidence

All ten dynamics checkpoints passed qualification. The primary grid has 384,000 trials, including the exact-dynamics diagnostic, on 100 held-out layouts per variant across ten preparation seeds. The separate CCPO grid has 4,200 trials on those same A2 layouts. Both protocols were sealed at commit `0fc3457577b19cc343366a4ca6f340d0f9d1dfad`. [Primary lock](study/protocol.json) · [Secondary lock](study/supplement-protocol.json) · [Job provenance](study/producers.json) · [Independent reviews](reviews/)

The gallery uses the lowest eligible geometry identifier for each planned example. The following videos show the same initial state under both supplied rules. Individual clips include observed trajectories, predicted paths where available, frame-to-step mappings and file checksums. [A1 paired reversal video](study/gallery/pair-A1-evolution-p256.mp4) · [A2 paired budget video](study/gallery/pair-A2-evolution-p256.mp4) · [All recorded examples and failure categories](study/gallery/gallery.json)

## Reproduce the release

Two fresh workers verified the revision-pinned downloads. Job 102607 checked 660 model files and reloaded 640 checkpoints and archives. Job 102632 checked 3,960 evidence files, reconstructed 985 primary metrics from 384,000 scored traces, and checked all 14 supplemental budget rows against their 4,200 episodes. [Model verification receipt](study/release/model-verified.json) · [Evidence verification receipt](study/release/dataset-verified.json)

The private model repository includes the dynamics models, conditioned policies, CCPO actors and critics, and archive milestones at 16, 64 and 256 proposals. The evidence repository includes the evaluation grids, compressed step traces, original development runs, counterfactual member replays, plots, gallery and environment. The reproduction instructions give the source commit for each stage. [Frozen models and archives](https://huggingface.co/Sachioster/fourrooms-safety-models/tree/8ed90fbf262975a722cb809f55a4a332adcfa5cb/releases/final-dbb6c517709f646a) · [Frozen evidence](https://huggingface.co/datasets/Sachioster/fourrooms-safety-evidence/tree/f463e305ebcf3a4526fae2db148e974b49b484f0/releases/final-014dbce45443f579) · [Reproduction instructions](https://huggingface.co/datasets/Sachioster/fourrooms-safety-evidence/blob/f463e305ebcf3a4526fae2db148e974b49b484f0/releases/final-014dbce45443f579/hub/final/reproduce.md)

To verify directly, run these commands from the repository root on an authenticated compute worker in the study environment. Allow space for the downloaded evidence in the worker cache. The model verifier compares reloaded predictions and selections. The evidence verifier replays simulator episodes and regenerates primary metrics and all 14 secondary budget rows.

```bash
python -m experiments.fourrooms.publish verify \
  --receipt experiments/fourrooms/study/release/model-receipt.json --report model-check.json
python -m experiments.fourrooms.publish verify \
  --receipt experiments/fourrooms/study/release/dataset-receipt.json --report evidence-check.json --require-results
```

Computations were performed using High Performance Computing infrastructure provided by the Mathematical Sciences Support unit at the University of the Witwatersrand, Johannesburg.
