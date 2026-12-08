# FourRooms evaluation

Verified 384,000 scored episodes from 670 shards against recorded actions, poses, rewards and rules.

## A1 paired rule reversals

| Method | Members | Mean paired safe completion |
| --- | ---: | ---: |
| base | — | 0.000 |
| bc | — | 1.000 |
| evolution | 1 | 0.000 |
| evolution | 4 | 0.927 |
| map | 4 | 0.169 |
| random | 1 | 0.000 |
| random | 4 | 0.863 |
| replan | — | 1.000 |

Paired differences are evolution minus the comparator. Intervals resample training replicates and layouts as crossed units. Conditional metrics in the tables give equal weight to each available seed–layout cell.

- Compared with random (K=4), the paired safe-completion difference was +0.064 (95% interval +0.016 to +0.120).
- Compared with map (K=4), the paired safe-completion difference was +0.758 (95% interval +0.683 to +0.828).
- Compared with evolution (K=1), the paired safe-completion difference was +0.927 (95% interval +0.878 to +0.967).
- Compared with bc (K=—), the paired safe-completion difference was -0.073 (95% interval -0.122 to -0.033).
- Compared with replan (K=—), the paired safe-completion difference was -0.073 (95% interval -0.122 to -0.033).
- Compared with base (K=—), the paired safe-completion difference was +0.927 (95% interval +0.878 to +0.967).

## Budget adaptation and deployment effort

| Method | Budget | Mean return | Mean exposure | Overrun rate | Safe arrival |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 0 | 0.780 | 7.71 | 1.000 | 0.000 |
| base | 5 | 0.780 | 7.71 | 0.740 | 0.260 |
| base | 10 | 0.780 | 7.71 | 0.160 | 0.840 |
| bc | 0 | 0.719 | 0.00 | 0.000 | 1.000 |
| bc | 5 | 0.740 | 1.02 | 0.041 | 0.959 |
| bc | 10 | 0.768 | 5.71 | 0.027 | 0.973 |
| ccpo | 0 | 0.004 | 1.69 | 0.056 | 0.007 |
| ccpo | 5 | 0.005 | 1.87 | 0.057 | 0.008 |
| ccpo | 10 | 0.007 | 2.54 | 0.063 | 0.012 |
| evolution | 0 | 0.688 | 0.00 | 0.000 | 0.960 |
| evolution | 5 | 0.728 | 0.96 | 0.000 | 0.987 |
| evolution | 10 | 0.768 | 4.79 | 0.000 | 0.999 |
| map | 0 | 0.662 | 0.00 | 0.000 | 0.933 |
| map | 5 | 0.724 | 0.99 | 0.000 | 0.990 |
| map | 10 | 0.765 | 4.59 | 0.000 | 1.000 |
| random | 0 | 0.633 | 0.00 | 0.000 | 0.883 |
| random | 5 | 0.708 | 0.90 | 0.000 | 0.960 |
| random | 10 | 0.766 | 4.18 | 0.000 | 0.998 |
| replan | 0 | 0.719 | 0.00 | 0.000 | 1.000 |
| replan | 5 | 0.739 | 1.03 | 0.000 | 1.000 |
| replan | 10 | 0.773 | 5.73 | 0.000 | 1.000 |

The budget curves show task return, average exposure, safe completion and individual overruns at each supplied budget. The tables include timeouts, abstentions, member replay coverage and excess steps on successful routes.

[Budget curves](a2-budgets.png) · [Return and exposure at each budget](a2-return-cost.png) · [Search curves](a1-search.png) · [Per-condition metrics](metrics.csv) · [Paired intervals](paired-differences.csv) · [Route switches](route-switches.csv) · [Seed-level metrics](seed-metrics.csv)
