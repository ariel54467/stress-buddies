# models/

Trained artifacts. Small files the API needs are kept in git; big ones are re-created by the scripts.

| File | What | Made by | In git |
|---|---|---|---|
| `forgetting_lgbm_portable.txt` + `.json` | **served** forgetting model: LightGBM on portable features + recent form, trained per answer (+ metadata: features, prior, test metrics) | `scripts/train_forgetting.py` | yes |
| `hlr_portable.json` | 3-weight half-life regression (log-loss objective), API fallback | same | yes |
| `forgetting_best_full.joblib` | best model overall (uses Duolingo-only features) | same | no |
| `hlr_full.npz` | HLR with ~19k word weights (paper objective) | same | no |
| `bkt_params.json` | **served** BKT parameters: 149 ASSISTments concepts, `default` (all concepts pooled, slip <= 0.1) for new concepts, and the `personal_prior` weights | `scripts/train_tracing.py` | yes |
| `dkt_assist09.pt` + `.json` | DKT weights (bigger LSTM + response times; + training curve) | same | `.json` only |
| `mood_text/` | **served** chat-mood model: multilingual MiniLM fine-tuned on GoEmotions (5 states), fp16, ~240 MB | `scripts/train_mood.py` | no |
| `mood_tfidf.joblib` | TF-IDF + logistic regression mood baseline, API fallback without the transformer | same | no |
| `notes_retrieval.json` | **served** notes search: embedding model (`qwen3-0.6b` = Qwen/Qwen3-Embedding-0.6B), mode (dense), "is this in my notes?" thresholds per model, the evaluation numbers | `scripts/eval_retrieval.py` | yes |

The notes search model itself is not stored here: it is downloaded once (~1.2 GB) into the Hugging Face
cache (`~/.cache/huggingface`) the first time it is used. `scripts/eval_retrieval.py` downloads all five
candidates (~5 GB).

The API loads models in this order, so it runs even with no files at all:

- forgetting (`forgetting/predictor.py`): LightGBM portable → `hlr_portable.json` → built-in default weights
- chat mood (`mood/text_model.py`): `mood_text/` → `mood_tfidf.joblib` → keyword rules
  (`MOOD_TEXT_MODEL=tfidf` or `lexicon` caps the choice, e.g. for fast tests)
- notes search (`api/notes_service.py`): the embedder in `notes_retrieval.json` → `hashing` (hashed keywords,
  no download; `NOTES_EMBEDDER=hashing` forces it, e.g. for fast tests). Documents embedded by another
  model are re-embedded on their first search.
- chat answers + quizzes: Claude when credentials are configured (`ANTHROPIC_API_KEY`), else offline
  (quoted lines + rule-made questions); `STRESSBUDDIES_LLM=offline` forces offline.
