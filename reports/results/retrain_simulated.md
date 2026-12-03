# Retraining on SIMULATED data

SIMULATED students (15 students, 21 days, seed 0; stressbuddies/simulation.py) - NOT real data

1905 answers by 15 users. Split by time: train before 2026-12-20 13:45, validation until 2026-12-23 14:31, test after (review answers: 844 / 230 / 291).

## Forgetting model (test = the last 20% of the time span)

| model | val_log_loss | val_AUC | test_log_loss | test_AUC | test_mean_pred | test_mean_true |
|---|---|---|---|---|---|---|
| Own LightGBM (our answers only) | 0.6054 | 0.7423 | 0.5896 | 0.7495 | 0.5102 | 0.5017 |
| Public + own (fine-tuned) | 0.6078 | 0.7414 | 0.5947 | 0.7461 | 0.5147 | 0.5017 |
| Public LightGBM (Duolingo, served now) | 0.6609 | 0.6458 | 0.6526 | 0.6903 | 0.5338 | 0.5017 |
| Global forgetting curve | 0.6796 | 0.6199 | 0.6830 | 0.6077 | 0.4727 | 0.5017 |
| Always predict the average | 0.7270 | 0.5000 | 0.7336 | 0.5000 | 0.6410 | 0.5017 |

**Own LightGBM (our answers only)** (picked on the validation window) vs the public model on the test window: log-loss 0.5896 vs 0.6526, AUC 0.749 vs 0.690 -> the own-data model wins.

## Scheduling: when is each topic due again right after a test answer? (rule: recall < 90%)

| model | rule | due within 1 hour | due after 1 year | median days | in between |
|---|---|---|---|---|---|
| Public LightGBM (Duolingo, served now) | recall < 90% | 1.000 | 0.000 | 0.007 | 0.000 |
| Public LightGBM (Duolingo, served now) | lost 10% of it | 0.000 | 0.017 | 11.461 | 0.983 |
| Own LightGBM (our answers only) | recall < 90% | 0.907 | 0.000 | 0.007 | 0.093 |
| Own LightGBM (our answers only) | lost 10% of it | 0.000 | 0.000 | 1.057 | 1.000 |
| Public + own (fine-tuned) | recall < 90% | 0.979 | 0.000 | 0.007 | 0.021 |
| Public + own (fine-tuned) | lost 10% of it | 0.000 | 0.000 | 1.256 | 1.000 |

## Knowledge tracing (next-answer prediction, test window)

| model | test_log_loss | test_AUC | test_answers |
|---|---|---|---|
| BKT as served (defaults + personal start) | 0.7044 | 0.7011 | 303 |
| BKT refitted per concept on our answers | 0.7907 | 0.6872 | 303 |

## Over 5 simulated classes (seeds 0-4)

| model | test_log_loss_mean | test_log_loss_sd | test_AUC_mean | test_AUC_sd |
|---|---|---|---|---|
| Own LightGBM (our answers only) | 0.5921 | 0.0245 | 0.7593 | 0.0250 |
| Public + own (fine-tuned) | 0.5948 | 0.0176 | 0.7608 | 0.0290 |
| Public LightGBM (Duolingo, served now) | 0.6296 | 0.0139 | 0.7267 | 0.0291 |
| Global forgetting curve | 0.6808 | 0.0228 | 0.6033 | 0.0606 |
| Always predict the average | 0.7228 | 0.0258 | 0.5000 | 0.0000 |

Own LightGBM beat the public model in 5 of 5 classes.

Served: no (--serve not given)

Figure: `reports/figures/p4b_simulated_forgetting.png`
Run time: 2.7 s