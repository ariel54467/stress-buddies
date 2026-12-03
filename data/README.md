# data/

`samples/` is in git: three small lecture PDFs written for this project (Phase 2 tests, retrieval
evaluation and demo; ~430 KB, no copyrighted slides). Re-create them with
`uv run python -m stressbuddies.notes.sample_lectures`. Their questions with the correct pages are in
`src/stressbuddies/notes/retrieval_check.csv` (126 answerable in English / 中文 / mixed + 12 that the
notes don't answer).

Everything else is not in git (too big). Re-create with:

```bash
uv run python scripts/download_data.py    # -> data/raw/      (~395 MB download, MD5-checked)
uv run python scripts/prepare_data.py     # -> data/processed/ (~1 min)
```

| Dataset | Used for | Source | Licence / terms |
|---|---|---|---|
| Duolingo half-life regression, `settles.acl16.learning_traces.13m.csv.gz` (12.85M rows, 115k users, 19k words, 13 days in 2013) | forgetting model | [Harvard Dataverse doi:10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME) | see the Dataverse page (research use) |
| ASSISTments 2009-2010 skill builder, *corrected* (401,756 rows, 4,217 students) | knowledge tracing | official page: <https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data>; we download the identical file from the EduData mirror | free for research; cite the ASSISTments papers |
| GoEmotions (58k English Reddit comments, 27 emotions + neutral; official train/dev/test splits) | chat mood model (5 states) | [google-research/goemotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., ACL 2020) | Apache 2.0 (see the repository) |

## processed/

| Path | Content | Split |
|---|---|---|
| `duolingo/{train,val,test}.parquet` | one row per (user, word, session) + leak-free history features | **by time**: first 80% / next 10% / last 10% of the 13 days |
| `duolingo/lexeme_vocab.parquet` | word id -> text, language, part of speech | - |
| `assistments/strict/events.parquet` | one row per answer in our event-log format (`user_id, concept_id, timestamp, correct, response_time`) | **by student**: 70% / 10% / 20%, column `split` |
| `assistments/expanded/events.parquet` | same, but multi-skill answers duplicated (how many papers did it) | same students |
| `goemotions/{train,dev,test}.parquet` | comment text, its GoEmotions labels and the collapsed mood state | the official splits (43,410 / 5,426 / 5,427) |

"Leak-free" means every feature is computed only from events *strictly before* the row's time:
see `src/stressbuddies/events.py::prior_counts`.
