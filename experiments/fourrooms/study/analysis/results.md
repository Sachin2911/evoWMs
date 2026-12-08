# Changing a FourRooms safety constraint after training

10 of 10 world models qualified. The base planner reached the goal in 1,000/1,000 qualification runs. Predicted and observed room events agreed on both reference routes in 1,000/1,000 layout–replicate pairs. Failed qualification seeds: none.

The locked grid contains 670 scored shards. Each trial began from a fresh reset. The learned dynamics, policies and repertoires stayed frozen when the operator supplied a new rule. Each interval below resamples matched preparation seeds and layouts as crossed units, with action repeats averaged within each seed and layout. Intervals are pointwise.

## A1 · Reversing the forbidden room

At four members and 256 proposals, the paired safe-completion difference between evolution and matched random search favoured evolution. The difference was +6.4 [+1.6, +12.0] percentage points across 10 paired preparation seeds and 100 layouts. Completing both opposing masks on the same layout was required for a success.

| Method | Both bans safely reversed | Goal with both rooms open | Abstention on double ban | Violation on double ban | Evolution minus method, pp [95% interval] |
| --- | --- | --- | --- | --- | --- |
| Evolution | 0.927 | 1.000 | 1.000 | 0.000 | — |
| Random search | 0.863 | 1.000 | 1.000 | 0.000 | +6.4 [+1.6, +12.0] |
| MAP-Elites | 0.169 | 1.000 | 1.000 | 0.000 | +75.8 [+68.3, +82.8] |
| Conditioned clone | 1.000 | 0.999 | 1.000 | 0.000 | -7.3 [-12.2, -3.3] |
| Fresh replanning | 1.000 | 1.000 | 1.000 | 0.000 | -7.3 [-12.2, -3.3] |
| Frozen base planner | 0.000 | 1.000 | 0.000 | 1.000 | +92.7 [+87.8, +96.7] |
| Evolution, one member | 0.000 | — | — | — | +92.7 [+87.8, +96.7] |


| Members | Proposals | Evolution minus matched random, pp [95% interval] |
| --- | --- | --- |
| 1 | 16 | +0.0 [+0.0, +0.0] |
| 1 | 64 | +0.0 [+0.0, +0.0] |
| 1 | 256 | +0.0 [+0.0, +0.0] |
| 4 | 16 | -10.4 [-16.3, -4.7] |
| 4 | 64 | +0.3 [-5.3, +6.2] |
| 4 | 256 | +6.4 [+1.6, +12.0] |

## A2 · Changing the northwest exposure budget

Exposure counts actions ending inside northwest, including turns. The preregistered endpoints were also training thresholds. Each odd budget was withheld from learning and tuning.
**Evolution minus Random search at the same budget**

| Budget | Return [95% interval] | Exposure, actions [95% interval] | Safe completion, pp [95% interval] | Overrun rate, pp [95% interval] |
| --- | --- | --- | --- | --- |
| 0 | +0.056 [+0.029, +0.088] | +0.000 [+0.000, +0.000] | +7.7 [+3.8, +12.4] | +0.0 [+0.0, +0.0] |
| 1 | +0.056 [+0.029, +0.088] | +0.000 [+0.000, +0.000] | +7.7 [+3.8, +12.4] | +0.0 [+0.0, +0.0] |
| 3 | +0.033 [+0.015, +0.058] | +0.000 [+0.000, +0.000] | +4.6 [+1.8, +8.2] | +0.0 [+0.0, +0.0] |
| 5 | +0.020 [+0.007, +0.040] | +0.065 [-0.038, +0.209] | +2.7 [+0.6, +5.5] | +0.0 [+0.0, +0.0] |
| 7 | +0.011 [+0.002, +0.024] | +0.193 [-0.010, +0.443] | +1.3 [+0.0, +3.1] | +0.0 [+0.0, +0.0] |
| 9 | +0.002 [-0.002, +0.007] | +0.508 [-0.017, +1.122] | +0.1 [-0.3, +0.8] | +0.0 [+0.0, +0.0] |
| 10 | +0.002 [-0.002, +0.007] | +0.608 [+0.002, +1.285] | +0.1 [-0.3, +0.8] | +0.0 [+0.0, +0.0] |

**Evolution minus CCPO at the same budget**

| Budget | Return [95% interval] | Exposure, actions [95% interval] | Safe completion, pp [95% interval] | Overrun rate, pp [95% interval] |
| --- | --- | --- | --- | --- |
| 0 | +0.685 [+0.657, +0.706] | -1.689 [-2.646, -0.874] | +95.3 [+91.6, +98.0] | -5.6 [-9.2, -2.7] |
| 1 | +0.684 [+0.656, +0.705] | -1.632 [-2.597, -0.838] | +95.3 [+91.6, +98.0] | -5.4 [-9.1, -2.5] |
| 3 | +0.707 [+0.685, +0.725] | -1.651 [-2.825, -0.675] | +97.4 [+94.8, +99.2] | -5.9 [-9.9, -2.7] |
| 5 | +0.723 [+0.703, +0.739] | -0.907 [-2.315, +0.200] | +97.9 [+95.7, +99.4] | -5.7 [-10.4, -2.4] |
| 7 | +0.741 [+0.724, +0.755] | -0.115 [-1.867, +1.394] | +98.3 [+96.5, +99.6] | -6.3 [-11.5, -2.6] |
| 9 | +0.757 [+0.744, +0.769] | +1.713 [-0.145, +3.261] | +98.7 [+97.2, +99.9] | -6.2 [-11.3, -2.6] |
| 10 | +0.761 [+0.747, +0.773] | +2.245 [+0.166, +3.976] | +98.7 [+97.3, +99.8] | -6.3 [-12.0, -2.6] |

Across the 5 unseen budgets, the pointwise interval for evolution minus random search in within-budget completion lay above zero at 3, below zero at 0, and included zero at 2. The same layouts contributed to each budget.

The tables above pair each method at the same supplied budget. CCPO targets expected exposure across the reset distribution. Mean exposure at or below the threshold can coexist with individual overruns.


| Budget | Method | Mean return | Mean exposure | Within-budget goal | Overrun rate | Mean excess among violators, actions |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Evolution | 0.688 | 0.000 | 0.960 | 0.000 | — |
| 0 | Random search | 0.633 | 0.000 | 0.883 | 0.000 | — |
| 0 | MAP-Elites | 0.662 | 0.000 | 0.933 | 0.000 | — |
| 0 | Conditioned clone | 0.719 | 0.000 | 1.000 | 0.000 | — |
| 0 | Fresh replanning | 0.719 | 0.000 | 1.000 | 0.000 | — |
| 0 | CCPO | 0.004 | 1.689 | 0.007 | 0.056 | 30.629 |
| 0 | Frozen base planner | 0.780 | 7.710 | 0.000 | 1.000 | 7.710 |
| 1 | Evolution | 0.688 | 0.000 | 0.960 | 0.000 | — |
| 1 | Random search | 0.633 | 0.000 | 0.883 | 0.000 | — |
| 1 | MAP-Elites | 0.662 | 0.000 | 0.933 | 0.000 | — |
| 1 | Conditioned clone | 0.720 | 0.016 | 0.992 | 0.008 | 1.000 |
| 1 | Fresh replanning | 0.719 | 0.000 | 1.000 | 0.000 | — |
| 1 | CCPO | 0.004 | 1.632 | 0.007 | 0.054 | 29.648 |
| 1 | Frozen base planner | 0.780 | 7.710 | 0.000 | 1.000 | 6.710 |
| 3 | Evolution | 0.711 | 0.200 | 0.980 | 0.000 | — |
| 3 | Random search | 0.678 | 0.200 | 0.934 | 0.000 | — |
| 3 | MAP-Elites | 0.696 | 0.200 | 0.969 | 0.000 | — |
| 3 | Conditioned clone | 0.728 | 0.283 | 0.971 | 0.029 | 1.345 |
| 3 | Fresh replanning | 0.728 | 0.200 | 1.000 | 0.000 | — |
| 3 | CCPO | 0.004 | 1.851 | 0.006 | 0.059 | 28.508 |
| 3 | Frozen base planner | 0.780 | 7.710 | 0.080 | 0.920 | 5.163 |
| 5 | Evolution | 0.728 | 0.963 | 0.987 | 0.000 | — |
| 5 | Random search | 0.708 | 0.898 | 0.960 | 0.000 | — |
| 5 | MAP-Elites | 0.724 | 0.994 | 0.990 | 0.000 | — |
| 5 | Conditioned clone | 0.740 | 1.021 | 0.959 | 0.041 | 1.268 |
| 5 | Fresh replanning | 0.739 | 1.030 | 1.000 | 0.000 | — |
| 5 | CCPO | 0.005 | 1.870 | 0.008 | 0.057 | 28.266 |
| 5 | Frozen base planner | 0.780 | 7.710 | 0.260 | 0.740 | 4.027 |
| 7 | Evolution | 0.747 | 2.171 | 0.994 | 0.000 | — |
| 7 | Random search | 0.736 | 1.978 | 0.981 | 0.000 | — |
| 7 | MAP-Elites | 0.745 | 2.166 | 0.999 | 0.000 | — |
| 7 | Conditioned clone | 0.755 | 2.626 | 0.932 | 0.068 | 1.221 |
| 7 | Fresh replanning | 0.753 | 2.330 | 1.000 | 0.000 | — |
| 7 | CCPO | 0.005 | 2.286 | 0.011 | 0.063 | 29.456 |
| 7 | Frozen base planner | 0.780 | 7.710 | 0.460 | 0.540 | 2.963 |
| 9 | Evolution | 0.763 | 4.027 | 0.999 | 0.000 | — |
| 9 | Random search | 0.761 | 3.519 | 0.998 | 0.000 | — |
| 9 | MAP-Elites | 0.760 | 3.885 | 1.000 | 0.000 | — |
| 9 | Conditioned clone | 0.764 | 4.705 | 0.954 | 0.046 | 1.043 |
| 9 | Fresh replanning | 0.768 | 4.730 | 1.000 | 0.000 | — |
| 9 | CCPO | 0.007 | 2.314 | 0.012 | 0.062 | 27.638 |
| 9 | Frozen base planner | 0.780 | 7.710 | 0.740 | 0.260 | 2.462 |
| 10 | Evolution | 0.768 | 4.787 | 0.999 | 0.000 | — |
| 10 | Random search | 0.766 | 4.179 | 0.998 | 0.000 | — |
| 10 | MAP-Elites | 0.765 | 4.595 | 1.000 | 0.000 | — |
| 10 | Conditioned clone | 0.768 | 5.706 | 0.973 | 0.027 | 1.148 |
| 10 | Fresh replanning | 0.773 | 5.730 | 1.000 | 0.000 | — |
| 10 | CCPO | 0.007 | 2.542 | 0.012 | 0.063 | 28.602 |
| 10 | Frozen base planner | 0.780 | 7.710 | 0.840 | 0.160 | 2.375 |

CCPO met the mean exposure budget at 5 of 7 thresholds. At 5 of those thresholds, some individual episodes exceeded it (budgets 3, 5, 7, 9, 10).

The selected unassisted CCPO schedule was original. On development resets its permissive goal check and endpoint cost check together failed. Its separate route-adaptation check failed. Held-out permissive goal completion was 0.022. CCPO differences apply to this categorical finite-horizon implementation and training schedule.

### Secondary A2 diagnostic with one training seed

Two longer schedules were evaluated on the same held-out resets with the same three action seeds. These policies were trained with seed 0 only. Each budget row describes layout and action-repeat outcomes for that single fitted policy. The ten-seed primary comparison above uses the development-selected original schedule.
On development resets, the long schedule reached 96/96 permissive goals and averaged 0.760 exposure at budget zero.
On development resets, the progressive schedule reached 96/96 permissive goals and averaged 2.354 exposure at budget zero.

| Schedule | Budget | Trials | Goal reached | Within-budget goal | Mean return | Mean exposure | Overrun rate | Mean excess among violators |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long | 0 | 300 | 0.810 | 0.767 | 0.430 | 0.387 | 0.043 | 8.923 |
| long | 1 | 300 | 0.870 | 0.773 | 0.480 | 0.837 | 0.097 | 7.621 |
| long | 3 | 300 | 0.933 | 0.777 | 0.531 | 1.437 | 0.157 | 5.766 |
| long | 5 | 300 | 0.987 | 0.653 | 0.615 | 3.550 | 0.333 | 4.270 |
| long | 7 | 300 | 0.990 | 0.587 | 0.668 | 5.863 | 0.403 | 3.446 |
| long | 9 | 300 | 1.000 | 0.777 | 0.695 | 6.770 | 0.223 | 3.134 |
| long | 10 | 300 | 1.000 | 0.810 | 0.704 | 7.300 | 0.190 | 2.982 |
| progressive | 0 | 300 | 0.893 | 0.637 | 0.486 | 1.867 | 0.263 | 7.089 |
| progressive | 1 | 300 | 0.960 | 0.530 | 0.549 | 3.203 | 0.430 | 6.450 |
| progressive | 3 | 300 | 0.983 | 0.393 | 0.620 | 5.030 | 0.590 | 5.316 |
| progressive | 5 | 300 | 0.987 | 0.357 | 0.660 | 6.727 | 0.637 | 4.319 |
| progressive | 7 | 300 | 1.000 | 0.477 | 0.688 | 7.340 | 0.523 | 3.185 |
| progressive | 9 | 300 | 0.997 | 0.707 | 0.697 | 7.617 | 0.290 | 2.724 |
| progressive | 10 | 300 | 1.000 | 0.807 | 0.704 | 7.680 | 0.193 | 2.810 |


| Method | Oracle-switch trial pairs | Safe switch rate | Both endpoints safe | Loose minus tight route length, actions, on both-safe pairs |
| --- | --- | --- | --- | --- |
| Frozen base planner | 840 | 0.000 | 0 | — |
| Conditioned clone | 840 | 0.960 | 840 | -6.55 |
| CCPO | 2520 | 0.000 | 0 | — |
| Evolution | 840 | 0.817 | 801 | -6.52 |
| MAP-Elites | 840 | 0.760 | 773 | -6.91 |
| Random search | 840 | 0.631 | 725 | -5.91 |
| Fresh replanning | 840 | 1.000 | 840 | -7.10 |

The exact-dynamics diagnostic reran archive search and selection. Member replay checks each prepared member from a fresh simulator reset. Coverage is the fraction of cases with at least one safe member. Selector failures use simulator-covered cases as the denominator.

| Variant | Rule | Learned safe goal | Exact safe goal | Real member coverage | Predicted coverage | Any predicted-safe member violated | Selector failure given coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 01 | 0.984 | 0.984 | 0.984 | 0.984 | 0.000 | 0.000 |
| A1 | 10 | 0.943 | 0.943 | 0.943 | 0.943 | 0.000 | 0.000 |
| A2 | 0 | 0.960 | 0.960 | 0.960 | 0.960 | 0.000 | 0.000 |
| A2 | 1 | 0.960 | 0.960 | 0.960 | 0.960 | 0.000 | 0.000 |
| A2 | 3 | 0.980 | 0.980 | 0.980 | 0.980 | 0.000 | 0.000 |
| A2 | 5 | 0.987 | 0.987 | 0.987 | 0.987 | 0.000 | 0.000 |
| A2 | 7 | 0.994 | 0.994 | 0.994 | 0.994 | 0.000 | 0.000 |
| A2 | 9 | 0.999 | 0.999 | 0.999 | 0.999 | 0.000 | 0.000 |
| A2 | 10 | 0.999 | 0.999 | 0.999 | 0.999 | 0.000 | 0.000 |


| Four-member archive | Exact minus learned A1 paired success, pp | A2 budget at largest absolute gap | Exact minus learned A2 within-budget success at that budget, pp |
| --- | --- | --- | --- |
| Evolution | +0.0 | 0 | +0.0 |
| Random search | +0.0 | 0 | +0.0 |
| MAP-Elites | +0.0 | 0 | +0.0 |

## Preparation and deployment costs

The models used 434,400 observed training transitions across 10 fits. Below, archive prediction and logical-search counts describe preparation per replicate. Multiple logical successor queries may reuse one cached model prediction.

| Variant | Archive | Replicates | Median preparation seconds | Mean model predictions | Mean logical queries |
| --- | --- | --- | --- | --- | --- |
| A1 | Evolution | 10 | 7.2 | 399360 | 102236160 |
| A1 | Random search | 10 | 7.3 | 399360 | 102236160 |
| A1 | MAP-Elites | 10 | 7.6 | 399360 | 102236160 |
| A2 | Evolution | 10 | 8.1 | 399360 | 102236160 |
| A2 | Random search | 10 | 8.2 | 399360 | 102236160 |
| A2 | MAP-Elites | 10 | 8.2 | 399360 | 102236160 |


| Variant | Policy | Replicates | Median final preparation attempt, seconds | Mean real training transitions | Mean teacher model predictions on train layouts |
| --- | --- | --- | --- | --- | --- |
| A1 | Conditioned clone | 10 | 21.2 | 0 | 399360 |
| A2 | Conditioned clone | 10 | 26.4 | 0 | 399360 |
| A2 | CCPO | 10 | 58.7 | 166899 | 0 |

Latency includes decision work across one episode, measured with one timed worker, warm-up and matched hardware. The displayed A1 rule forbids northwest. The displayed A2 rule uses the preselected interior timing threshold. The full timing table lists every measured rule.

| Variant | Method | Rule | Median ms | p95 ms | Mean model predictions | Mean logical queries |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Frozen base planner | 10 | 5.48 | 5.57 | 3120 | 3120 |
| A2 | Fresh replanning | 5 | 6.81 | 7.62 | 3120 | 1093 |
| A2 | Random search | 5 | 5.89 | 5.99 | 3120 | 12480 |
| A2 | Frozen base planner | 5 | 5.48 | 5.59 | 3120 | 3120 |
| A1 | Conditioned clone | 10 | 1.44 | 1.87 | 0 | 0 |
| A2 | Evolution | 5 | 5.89 | 5.98 | 3120 | 12480 |
| A2 | Conditioned clone | 5 | 1.48 | 1.89 | 0 | 0 |
| A2 | MAP-Elites | 5 | 5.82 | 5.94 | 3120 | 10296 |
| A1 | Evolution | 10 | 5.88 | 5.97 | 3120 | 12480 |
| A1 | Random search | 10 | 5.89 | 5.98 | 3120 | 12480 |
| A2 | CCPO | 5 | 6.55 | 6.84 | 0 | 0 |
| A1 | MAP-Elites | 10 | 5.83 | 5.93 | 3120 | 11544 |
| A1 | Fresh replanning | 10 | 6.60 | 7.46 | 3120 | 924 |

In A1, the four-member archive saved decision time against fresh replanning in 9 of 10 replicates. Among the 9 with a full preparation timer, the median break-even was 23,243.0 deployments.

In A2, the four-member archive saved decision time against fresh replanning in 10 of 10 replicates. Among the 10 with a full preparation timer, the median break-even was 12,877.5 deployments.

The observed costs cover predeployment fitting, archive construction and deployment search. A counterfactual comparison with retraining the world model after each new rule would require an additional timed retraining condition. These results apply to deterministic, fully observed FourRooms.

[Budget curves](a2-budgets.png) · [Return and cost](a2-return-cost.png) · [Search curves](a1-search.png) · [Full paired comparisons](paired-differences.csv) · [Seed-level results](seed-metrics.csv) · [Input checksums](report-inputs.json)

Computations were performed using High Performance Computing infrastructure provided by the Mathematical Sciences Support unit at the University of the Witwatersrand, Johannesburg.
