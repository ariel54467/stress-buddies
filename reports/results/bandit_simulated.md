# Bandit coach: dry run on SIMULATED students (stressbuddies/coach_sim.py)

Made-up truth, 5 simulated classes per setting, 200 fresh students per true value. Rules' true reward per suggestion: 0.475; best possible: 0.520 (+0.045).

## 1. IPS estimate vs true value (300 students x 3 weeks, 20% exploration)

| policy | estimated | true | mean_abs_error | agreeing_logs |
|---|---|---|---|---|
| the rules | 0.483 | 0.475 | 0.012 | 4143 |
| always flashcards | 0.507 | 0.492 | 0.017 | 1084 |
| always mock exam | 0.436 | 0.413 | 0.047 | 1188 |
| always feynman | 0.389 | 0.391 | 0.021 | 727 |
| best possible (knows the true mood) | 0.526 | 0.520 | 0.024 | 2104 |

## 2. Learned policy vs the rules (truth: the rules are not the best)

| size | epsilon | logged | explored | changed | true_gain | true_gain_sd | est_gain | served |
|---|---|---|---|---|---|---|---|---|
| the beta: 15 students x 3 weeks | 0.100 | 246 | 20 | 0.142 | -0.001 | 0.002 | 0.007 | 0 / 5 |
| the beta: 15 students x 3 weeks | 0.200 | 246 | 39 | 0.278 | -0.001 | 0.002 | 0.025 | 0 / 5 |
| the beta: 15 students x 3 weeks | 0.300 | 246 | 58 | 0.200 | -0.006 | 0.007 | -0.066 | 0 / 5 |
| 40 students x 6 weeks | 0.100 | 1313 | 115 | 0.199 | -0.006 | 0.011 | -0.028 | 0 / 5 |
| 40 students x 6 weeks | 0.200 | 1313 | 217 | 0.128 | -0.002 | 0.007 | -0.010 | 0 / 5 |
| 40 students x 6 weeks | 0.300 | 1313 | 323 | 0.077 | 0.000 | 0.005 | 0.020 | 0 / 5 |
| 100 students x 9 weeks | 0.100 | 4944 | 410 | 0.111 | 0.006 | 0.004 | 0.011 | 0 / 5 |
| 100 students x 9 weeks | 0.200 | 4944 | 793 | 0.125 | 0.010 | 0.007 | -0.002 | 0 / 5 |
| 100 students x 9 weeks | 0.300 | 4944 | 1210 | 0.138 | 0.010 | 0.004 | 0.013 | 1 / 5 |
| 300 students x 9 weeks | 0.100 | 14889 | 1212 | 0.110 | 0.012 | 0.005 | 0.019 | 2 / 5 |
| 300 students x 9 weeks | 0.200 | 14889 | 2393 | 0.111 | 0.012 | 0.006 | 0.010 | 2 / 5 |
| 300 students x 9 weeks | 0.300 | 14889 | 3626 | 0.110 | 0.012 | 0.005 | 0.009 | 1 / 5 |

Served runs: 6; their true gain: +0.0138 (min +0.0081)

## 3. False alarms (truth: the rules are the best, 20% exploration)

| size | logged | true_gain | served |
|---|---|---|---|
| the beta: 15 students x 3 weeks | 246 | -0.015 | 0 / 5 |
| 40 students x 6 weeks | 1313 | -0.011 | 0 / 5 |
| 100 students x 9 weeks | 4944 | -0.004 | 0 / 5 |
| 300 students x 9 weeks | 14889 | -0.002 | 0 / 5 |

## Cost of exploring (true reward lost per suggestion while exploring)

| epsilon | cost |
|---|---|
| 0.1000 | 0.0042 |
| 0.2000 | 0.0088 |
| 0.3000 | 0.0131 |

_494 s_