| Model | Accuracy | Macro-F1 | F1 motivated | F1 okay | F1 tired | F1 stressed | F1 frustrated | Study chat (all) | en | 中文 | mixed | Train (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always 'okay' (majority class) | 0.441 | 0.122 | 0.00 | 0.61 | 0.00 | 0.00 | 0.00 | 0.38 | 0.40 | 0.40 | 0.33 | 0 |
| Keyword rules (English + 中文) | 0.496 | 0.276 | 0.29 | 0.63 | 0.00 | 0.31 | 0.15 | 0.93 | 0.96 | 0.90 | 0.93 | 0 |
| TF-IDF + logistic regression | 0.705 | 0.626 | 0.79 | 0.75 | 0.55 | 0.53 | 0.51 | 0.55 | 0.76 | 0.40 | 0.40 | 27 |
| Fine-tuned DistilBERT (English) | 0.733 | 0.666 | 0.83 | 0.75 | 0.61 | 0.55 | 0.60 | 0.62 | 0.96 | 0.40 | 0.33 | 195 |
| Fine-tuned multilingual MiniLM | 0.742 | 0.682 | 0.83 | 0.76 | 0.62 | 0.60 | 0.60 | 0.82 | 0.88 | 0.85 | 0.67 | 217 |
