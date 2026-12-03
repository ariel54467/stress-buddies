"""M6: which search finds the right slide? Compares keyword search (BM25), five multilingual embedding
models and hybrids on the sample lectures, picks the served setup and calibrates "is this in my notes?".

    uv run python scripts/eval_retrieval.py            # ~5 min with a GPU the first time (downloads ~5 GB)
    uv run python scripts/eval_retrieval.py --quick    # hashing + e5-small only

Test set (src/stressbuddies/notes/retrieval_check.csv): 42 questions x 3 languages (English, 中文, mixed)
about 3 decks (46 pages: English, mixed, mostly 中文) + 12 questions the notes do NOT answer. Each
question has its gold page(s). Selection rule, fixed before looking at results: highest MRR@10 over all
126 answerable questions; a model must embed a query in < 250 ms on CPU (the API runs on CPU).

Writes reports/results/notes_retrieval_*.csv|md, reports/figures/m6_*.png and models/notes_retrieval.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from stressbuddies.notes.chat import KEYWORD_MARGIN, KEYWORD_SHARE, keyword_share
from stressbuddies.notes.chunking import NAVIGATION_PENALTY, chunk_pages, embedding_text, is_navigation
from stressbuddies.notes.embed import EMBEDDERS, load_embedder
from stressbuddies.notes.pdf import parse_pdf
from stressbuddies.notes.retrieval import BM25, rrf, summarize_ranks
from stressbuddies.notes.sample_lectures import DECKS, build_deck_pdf
from stressbuddies.notes.text import tokens
from stressbuddies.paths import FIGURES, MODELS, RESULTS, ROOT

sys.stdout.reconfigure(encoding="utf-8")
log = logging.getLogger("eval_retrieval")
CHECK = ROOT / "src" / "stressbuddies" / "notes" / "retrieval_check.csv"
MAX_CPU_QUERY_MS = 250
POSITIVE_KEEP = 0.95  # "in my notes?" threshold keeps 95% of answerable questions


def load_corpus(tmp: Path) -> pd.DataFrame:
    rows = []
    for key, deck in DECKS.items():
        parsed = parse_pdf(build_deck_pdf(key, tmp / f"{key}.pdf"))
        for c in chunk_pages(parsed.pages):
            rows.append({"deck": key, "page": c.page, "heading": c.heading, "text": c.text, "lang": c.lang,
                         "embed_text": embedding_text(c.text, parsed.title), "doc_title": deck["title"],
                         "navigation": is_navigation(c.heading, c.page, c.text)})
    return pd.DataFrame(rows)


def load_questions() -> pd.DataFrame:
    q = pd.read_csv(CHECK, dtype=str, keep_default_na=False)
    q["gold"] = [{(d, int(p)) for p in pages.split(";")} if d else set() for d, pages in zip(q["deck"], q["pages"],
                                                                                              strict=True)]
    q["answerable"] = q["deck"] != ""
    return q


def ranked_keys(scores: np.ndarray, corpus: pd.DataFrame, k: int = 10) -> list[tuple[str, int]]:
    order = np.argsort(-scores, kind="stable")[:k]
    return list(zip(corpus["deck"].to_numpy()[order], corpus["page"].to_numpy()[order].astype(int), strict=True))


def evaluate(name: str, scores: np.ndarray, sims: np.ndarray | None, corpus, questions) -> tuple[dict, pd.DataFrame]:
    """scores: (n_questions, n_chunks). Returns summary row + per-question ranks."""
    per_q = []
    for i, q in enumerate(questions.itertuples()):
        keys = ranked_keys(scores[i], corpus)
        rank = next((r for r, key in enumerate(keys, 1) if key in q.gold), None)
        per_q.append({"setup": name, "id": q.id, "lang": q.lang, "answerable": q.answerable, "rank": rank,
                      "top_page": f"{keys[0][0]}:{keys[0][1]}",
                      "top_similarity": float(sims[i].max()) if sims is not None else np.nan})
    per_q = pd.DataFrame(per_q)
    pos = per_q[per_q["answerable"]]
    row = {"setup": name, **summarize_ranks(pos["rank"].tolist())}
    for lang in ("en", "zh", "mixed"):
        sub = pos[pos["lang"] == lang]
        s = summarize_ranks(sub["rank"].tolist())
        row[f"recall@1_{lang}"], row[f"mrr@10_{lang}"] = s["recall@1"], s["mrr@10"]
    return row, per_q


def cpu_latency_ms(key: str, queries: list[str]) -> float:
    """Median ms to embed one query on CPU (what the API uses)."""
    emb = load_embedder(key, "cpu")
    emb.embed_queries(queries[:2])  # warm-up
    times = []
    for q in queries[:20]:
        t = time.perf_counter()
        emb.embed_queries([q])
        times.append(1000 * (time.perf_counter() - t))
    return float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    t_start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        corpus = load_corpus(Path(tmp))
    questions = load_questions()
    log.info("corpus: %d chunks from %d decks; %d questions (%d answerable)", len(corpus), len(DECKS),
             len(questions), int(questions["answerable"].sum()))

    bm25 = BM25([tokens(t) for t in corpus["embed_text"]])
    bm25_scores = np.stack([bm25.scores(tokens(q)) for q in questions["question"]])
    rows, per_q = [], []
    r, pq = evaluate("BM25 (keywords)", bm25_scores, None, corpus, questions)
    rows.append({**r, "model": "-", "params_m": 0, "mode": "bm25"})
    per_q.append(pq)

    keys = ["hashing", "e5-small"] if args.quick else ["hashing", *EMBEDDERS]
    sims_by_key, timing = {}, []
    for key in keys:
        t = time.time()
        emb = load_embedder(key, args.device)
        load_s = time.time() - t
        t = time.time()
        P = emb.embed_passages(corpus["embed_text"].tolist())
        passages_s = time.time() - t
        Q = emb.embed_queries(questions["question"].tolist())
        sims = Q @ P.T
        sims_by_key[key] = sims
        params = EMBEDDERS[key].params_m if key in EMBEDDERS else 0
        label = {"hashing": "hashed keywords (no model)"}.get(key, EMBEDDERS[key].hf_id if key in EMBEDDERS else key)
        r, pq = evaluate(f"{key} dense", sims, sims, corpus, questions)
        rows.append({**r, "model": label, "params_m": params, "mode": "dense"})
        per_q.append(pq)
        r, pq = evaluate(f"{key} + BM25 (hybrid)", np.stack([rrf(s, b) for s, b in zip(sims, bm25_scores,
                                                                                        strict=True)]),
                         sims, corpus, questions)
        rows.append({**r, "model": label, "params_m": params, "mode": "hybrid"})
        per_q.append(pq)
        if key != "hashing":
            del emb
            from stressbuddies.notes import embed as embed_mod

            embed_mod._CACHE.clear()
            gc.collect()
            q_ms = cpu_latency_ms(key, questions["question"].tolist())
            t = time.time()
            load_embedder(key, "cpu").embed_passages(corpus["embed_text"].tolist())
            cpu_pages_s = time.time() - t
            embed_mod._CACHE.clear()
            gc.collect()
        else:
            q_ms, cpu_pages_s = 0.1, 0.0
        timing.append({"embedder": key, "load_s": load_s, f"embed_{len(corpus)}_pages_s_{args.device}": passages_s,
                       "cpu_ms_per_query": q_ms, f"cpu_s_{len(corpus)}_pages": cpu_pages_s})
        log.info("%-10s dense MRR %.3f | hybrid MRR %.3f | CPU %.0f ms/query", key, rows[-2]["mrr@10"],
                 rows[-1]["mrr@10"], q_ms)

    results = pd.DataFrame(rows)
    timing = pd.DataFrame(timing)
    per_q = pd.concat(per_q, ignore_index=True)

    # ---- choose the served setup (rule fixed in the docstring)
    lat = dict(zip(timing["embedder"], timing["cpu_ms_per_query"], strict=True))
    ok = results[results["mode"].isin(["dense", "hybrid"])].copy()
    ok["embedder"] = ok["setup"].str.split(" ").str[0]
    ok = ok[ok["embedder"].map(lambda k: lat.get(k, 1e9) < MAX_CPU_QUERY_MS)]
    best = ok.sort_values(["mrr@10", "params_m"], ascending=[False, True]).iloc[0]
    served_key, served_mode = best["embedder"], best["mode"]

    # ---- "is this in my notes?" threshold on the served model's top-1 cosine similarity
    top1 = sims_by_key[served_key].max(axis=1)
    pos = top1[questions["answerable"].to_numpy()]
    neg = top1[~questions["answerable"].to_numpy()]
    threshold = float(np.quantile(pos, 1 - POSITIVE_KEEP))
    from sklearn.metrics import roc_auc_score

    in_notes = {"threshold": round(threshold, 4), "answerable_kept": float((pos >= threshold).mean()),
                "unanswerable_rejected": float((neg < threshold).mean()),
                "auc_top1_similarity": float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                                           np.r_[pos, neg]))}
    log.info("served: %s (%s); in-notes threshold %.3f keeps %.0f%% answerable, rejects %.0f%% unanswerable",
             served_key, served_mode, threshold, 100 * in_notes["answerable_kept"],
             100 * in_notes["unanswerable_rejected"])
    # ... plus the keyword rescue used by the API (notes/chat.py: in_notes). Added after seeing
    # "What is a virtual short?" rejected at 0.47 on THIS set: optimistic.
    best_page = sims_by_key[served_key].argmax(axis=1)
    share = np.array([keyword_share(q, corpus["text"].iloc[j]) for q, j in zip(questions["question"], best_page,
                                                                               strict=True)])
    kw_ok = (top1 >= threshold) | ((top1 >= threshold - KEYWORD_MARGIN) & (share >= KEYWORD_SHARE))
    in_notes_kw = {"answerable_kept": float(kw_ok[questions["answerable"].to_numpy()].mean()),
                   "unanswerable_rejected": float((~kw_ok)[~questions["answerable"].to_numpy()].mean()),
                   "rule": f"similarity >= threshold, or >= threshold - {KEYWORD_MARGIN} and the best page contains "
                           f">= {KEYWORD_SHARE:.0%} of the question's words"}
    log.info("with the keyword rescue: keeps %.1f%% answerable, rejects %.0f%% unanswerable",
             100 * in_notes_kw["answerable_kept"], 100 * in_notes_kw["unanswerable_rejected"])

    # ---- ablation on the served model: no document title in the embedded text
    emb = load_embedder(served_key, args.device)
    P_plain = emb.embed_passages(corpus["text"].tolist())
    Q = emb.embed_queries(questions["question"].tolist())
    s_plain = Q @ P_plain.T
    scores = s_plain if served_mode == "dense" else np.stack([rrf(s, b) for s, b in zip(
        s_plain, bm25_scores, strict=True)])
    r, _ = evaluate(f"{served_key} {served_mode}, without the document title", scores, s_plain, corpus, questions)
    # navigation pages (title / outline / summary) ranked after content pages that match about as well.
    # Added after seeing outline slides win 5 of the 13 misses on THIS question set: optimistic.
    nav = corpus["navigation"].to_numpy(dtype=float)
    s_nav = sims_by_key[served_key] - NAVIGATION_PENALTY * nav
    scores_nav = s_nav if served_mode == "dense" else np.stack([rrf(s, b) for s, b in zip(s_nav, bm25_scores,
                                                                                          strict=True)])
    r_nav, pq_nav = evaluate(f"{served_key} {served_mode}, navigation pages -{NAVIGATION_PENALTY}", scores_nav,
                             sims_by_key[served_key], corpus, questions)
    per_q = pd.concat([per_q, pq_nav], ignore_index=True)
    ablation = pd.DataFrame([results[results["setup"] == best["setup"]].iloc[0].to_dict(),
                             {**r, "model": best["model"], "params_m": best["params_m"], "mode": served_mode},
                             {**r_nav, "model": best["model"], "params_m": best["params_m"], "mode": served_mode}])

    # ---- save
    cols = ["setup", "model", "params_m", "mode", "recall@1", "recall@3", "recall@5", "mrr@10",
            "recall@1_en", "recall@1_zh", "recall@1_mixed", "mrr@10_en", "mrr@10_zh", "mrr@10_mixed"]
    results = results[cols]
    results.to_csv(RESULTS / "notes_retrieval_results.csv", index=False)
    timing.to_csv(RESULTS / "notes_retrieval_timing.csv", index=False)
    per_q.to_csv(RESULTS / "notes_retrieval_per_question.csv", index=False)
    ablation[cols].to_csv(RESULTS / "notes_retrieval_ablation.csv", index=False)
    with open(RESULTS / "notes_retrieval_results.md", "w", encoding="utf-8") as f:
        f.write(results.round(3).to_markdown(index=False) + "\n\n" + timing.round(2).to_markdown(index=False) + "\n")
    # every model gets its own calibrated threshold (similarity scales differ between models), so the
    # API can switch embedder with NOTES_EMBEDDER and still say "not in your notes" sensibly
    ans = questions["answerable"].to_numpy()
    thresholds = {k: round(float(np.quantile(s.max(axis=1)[ans], 1 - POSITIVE_KEEP)), 4)
                  for k, s in sims_by_key.items()}
    served = {"embedder": served_key, "mode": served_mode, "min_similarity": in_notes["threshold"],
              "thresholds": thresholds, "navigation_penalty": NAVIGATION_PENALTY,
              "with_navigation_penalty": {k: round(float(r_nav[k]), 4) for k in ("recall@1", "recall@3", "mrr@10",
                                                                                 "recall@1_en", "recall@1_zh",
                                                                                 "recall@1_mixed")},
              "in_notes_check": in_notes, "in_notes_check_with_keywords": in_notes_kw,
              "metrics": {k: round(float(best[k]), 4) for k in cols[4:]},
              "cpu_ms_per_query": round(lat[served_key], 1), "evaluated_at": datetime.now(UTC).isoformat(),
              "test_set": f"{int(questions['answerable'].sum())} answerable + {int((~questions['answerable']).sum())} "
                          "unanswerable questions on the 3 sample decks (retrieval_check.csv)"}
    (MODELS / "notes_retrieval.json").write_text(json.dumps(served, indent=2), encoding="utf-8")
    make_figures(results, sims_by_key[served_key], questions, served_key, threshold)
    print(results.round(3).to_string(index=False))
    print(timing.round(2).to_string(index=False))
    print(ablation[cols].round(3).to_string(index=False))
    print(json.dumps(served, indent=2))
    log.info("done in %.1f min", (time.time() - t_start) / 60)


def make_figures(results: pd.DataFrame, sims: np.ndarray, questions: pd.DataFrame, served_key: str,
                 threshold: float) -> None:
    import matplotlib

    matplotlib.use("Agg")  # a script: write files, never open a window
    import matplotlib.pyplot as plt

    from stressbuddies.plotting import INK_2, SERIES, legend_above, pct_axis, use_style

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIGURES / name, bbox_inches="tight")
        plt.close(fig)

    use_style()
    names = ["hashing", *EMBEDDERS]
    labels = ["hashed\nkeywords", *names[1:]]
    get = {(r["setup"].split(" ")[0], r["mode"]): r for r in results.to_dict("records")}
    bm25 = results[results["mode"] == "bm25"].iloc[0]

    # 1) right slide first: each embedder alone vs fused with BM25
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    x = np.arange(len(names))
    for j, (mode, label) in enumerate([("dense", "embedding alone"), ("hybrid", "embedding + BM25 (RRF)")]):
        ax.bar(x + (j - 0.5) * 0.36, [get[(k, mode)]["recall@1"] for k in names], 0.33, color=SERIES[j],
               label=label)
    ax.axhline(bm25["recall@1"], color=INK_2, lw=1, ls="--")
    ax.text(-0.45, bm25["recall@1"] + 0.015, "BM25 keywords alone", color=INK_2, fontsize=9, ha="left")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    pct_axis(ax)
    ax.set_ylabel("top result is a correct page")
    ax.set_title("Finding the right slide (126 questions, 46 pages)", pad=26)
    legend_above(ax, ncols=2)
    save(fig, "m6_retrieval_models.png")

    # 2) by question language, embedding alone
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for j, (col, label) in enumerate([("recall@1_en", "English question"), ("recall@1_zh", "中文 question"),
                                      ("recall@1_mixed", "mixed question")]):
        vals = [bm25[col], *[get[(k, "dense")][col] for k in names]]
        ax.bar(np.arange(len(vals)) + (j - 1) * 0.26, vals, 0.23, color=SERIES[j], label=label)
    ax.set_xticks(np.arange(len(names) + 1), ["BM25", *labels])
    ax.set_ylim(0, 1)
    pct_axis(ax)
    ax.set_ylabel("top result is a correct page")
    ax.set_title("By the language of the question (slides: English, mixed, mostly 中文)", pad=26)
    legend_above(ax, ncols=3)
    save(fig, "m6_retrieval_by_language.png")

    # 3) "is this in my notes?" threshold
    top1 = sims.max(axis=1)
    ans = questions["answerable"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    bins = np.linspace(min(top1.min(), threshold) - 0.02, top1.max() + 0.02, 30)
    ax.hist([top1[ans], top1[~ans]], bins=bins, stacked=True, color=SERIES[:2], edgecolor="white", linewidth=0.6,
            label=["answerable from the notes", "not in the notes"])
    ax.axvline(threshold, color=INK_2, lw=1.2, ls="--")
    ax.text(threshold, ax.get_ylim()[1] * 0.9, f"  threshold {threshold:.2f}", color=INK_2, fontsize=9)
    ax.set_xlabel(f"similarity of the best-matching page ({served_key})")
    ax.set_ylabel("questions")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("“Is this in my notes?”: best similarity, answerable vs not", pad=26)
    legend_above(ax, ncols=2)
    save(fig, "m6_in_notes_threshold.png")


if __name__ == "__main__":
    main()
