| Data | Model | AUC (higher=better) | Accuracy | RMSE | Log-loss | Train time (s) |
|---|---|---|---|---|---|---|
| strict (1 row per answer) | DKT (LSTM, Phase 1 config) | 0.7533 | 0.7322 | 0.4253 | 0.5404 | 11 |
| strict (1 row per answer) | DKT (bigger LSTM + response time) | **0.7548** | 0.7357 | 0.4239 | 0.5374 | 13 |
| strict (1 row per answer) | Concept average (baseline) | 0.6321 | 0.6743 | 0.4599 | 0.6117 | 0 |
| strict (1 row per answer) | PFA (logistic regression) | 0.7052 | 0.7072 | 0.4431 | 0.5832 | 8 |
| strict (1 row per answer) | BKT (ours, EM) | 0.7143 | 0.7143 | 0.4385 | 0.5683 | 4 |
| strict (1 row per answer) | BKT, classic bounds (slip <= 0.1) | 0.7065 | 0.7056 | 0.4457 | 0.5890 | 2 |
| strict (1 row per answer) | BKT, every concept new: same start for everyone | 0.6781 | 0.6952 | 0.4535 | 0.6058 | 0 |
| strict (1 row per answer) | BKT, every concept new: personal start (served) | 0.7041 | 0.7128 | 0.4458 | 0.5911 | 6 |
| expanded (multi-skill rows duplicated) | DKT (LSTM, Phase 1 config) | 0.8236 | 0.7747 | 0.3910 | 0.4580 | 8 |
| expanded (multi-skill rows duplicated) | DKT (bigger LSTM + response time) | **0.8272** | 0.7773 | 0.3890 | 0.4540 | 15 |
| expanded (multi-skill rows duplicated) | Concept average (baseline) | 0.6249 | 0.6639 | 0.4634 | 0.6191 | 0 |
| expanded (multi-skill rows duplicated) | PFA (logistic regression) | 0.6992 | 0.7026 | 0.4459 | 0.5878 | 7 |
| expanded (multi-skill rows duplicated) | BKT (ours, EM) | 0.7079 | 0.7106 | 0.4413 | 0.5742 | 4 |
| expanded (multi-skill rows duplicated) | BKT, classic bounds (slip <= 0.1) | 0.7024 | 0.7012 | 0.4491 | 0.5970 | 2 |
| expanded (multi-skill rows duplicated) | BKT, every concept new: same start for everyone | 0.6837 | 0.6911 | 0.4548 | 0.6092 | 0 |
| expanded (multi-skill rows duplicated) | BKT, every concept new: personal start (served) | 0.7052 | 0.7093 | 0.4485 | 0.5974 | 5 |
