| Model | Accuracy | Macro-F1 | F1 motivated | F1 okay | F1 tired | F1 stressed | F1 frustrated | Study chat (all) | en | 中文 | mixed | Train (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Always 'okay' (majority class) | 0.401 | 0.115 | 0.00 | 0.57 | 0.00 | 0.00 | 0.00 | 0.38 | 0.40 | 0.40 | 0.33 | 0 |
| Keyword rules (English + 中文) | 0.460 | 0.264 | 0.27 | 0.59 | 0.00 | 0.31 | 0.15 | 0.93 | 0.96 | 0.90 | 0.93 | 0 |
| TF-IDF + logistic regression | 0.610 | 0.467 | 0.70 | 0.65 | 0.40 | 0.21 | 0.38 | 0.47 | 0.60 | 0.40 | 0.33 | 1 |
| Fine-tuned DistilBERT (English) | 0.598 | 0.421 | 0.70 | 0.62 | 0.34 | 0.00 | 0.45 | 0.48 | 0.64 | 0.40 | 0.33 | 45 |
| Fine-tuned multilingual MiniLM | 0.581 | 0.360 | 0.69 | 0.62 | 0.14 | 0.03 | 0.32 | 0.52 | 0.56 | 0.65 | 0.27 | 53 |
