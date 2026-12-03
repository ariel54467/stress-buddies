| Model | Features | Log-loss (lower=better) | AUC (higher=better) | MAE | AUC, new users | Train time (s) |
|---|---|---|---|---|---|---|
| Always predict the average | - | 0.3154 | 0.5000 | 0.1743 | 0.5000 | 0 |
| Global forgetting curve a*2^(-t/h) | - | 0.3148 | 0.5341 | 0.1689 | 0.5449 | 10 |
| Leitner system | - | 1.0674 | 0.5449 | 0.2348 | 0.5537 | 0 |
| Pimsleur method | - | 4.8450 | 0.5189 | 0.4452 | 0.5353 | 0 |
| HLR (ours, alpha=0.01, l2=0.001) | counts + word id | 0.6267 | 0.5374 | 0.1271 | 0.5464 | 29 |
| HLR -lex (3 weights) | counts | 0.6674 | 0.5341 | 0.1187 | 0.5449 | 2 |
| HLR, log-loss objective (ours) | counts + word id | 0.5941 | 0.5465 | 0.1566 | 0.5500 | 7 |
| HLR -lex, log-loss objective | counts | 0.5946 | 0.5462 | 0.1563 | 0.5496 | 4 |
| LightGBM (Phase 1 version, unweighted) | portable v1 (8) | 0.3013 | 0.6497 | 0.1669 | 0.6262 | 17 |
| LightGBM | portable (+ recent form) | 0.3005 | 0.6511 | 0.1631 | 0.6275 | 20 |
| LightGBM | full (+language, part of speech) | 0.3003 | 0.6522 | 0.1628 | 0.6289 | 28 |
| XGBoost (cuda) | full (+language, part of speech) | 0.3003 | 0.6524 | 0.1628 | 0.6289 | 17 |
| Small neural net (cuda) | full (+language, part of speech) | **0.3003** | 0.6520 | 0.1628 | 0.6279 | 28 |
