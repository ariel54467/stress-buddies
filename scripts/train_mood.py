"""M5b: chat text -> mood state. GoEmotions collapsed to 5 states; every model in one results table.

    uv run python scripts/train_mood.py           # baselines + 2 fine-tuned transformers (~10 min with a GPU)
    uv run python scripts/train_mood.py --quick   # 3,000 training comments, 1 epoch, saves nothing

Scored on (1) the GoEmotions test split (5,427 English Reddit comments, official split) and (2) a small
hand-written "study chat" check: 60 messages in English, 中文 and mixed, written for this project
(src/stressbuddies/mood/study_chat_check.csv) - a sanity check of the transfer to how students
actually type, not a benchmark.

Writes
    reports/results/mood_text_results.{csv,md}
    reports/results/mood_text_confusion.csv            served model, GoEmotions test
    reports/results/mood_study_chat_predictions.csv    every model on every check message
    models/mood_text/                                  served transformer (multilingual, fp16 on disk)
    models/mood_tfidf.joblib                           TF-IDF baseline (API fallback without transformers)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from stressbuddies.data.goemotions import load_split
from stressbuddies.mood.states import FATIGUE_WORDS, STATES
from stressbuddies.mood.text_model import (
    TFIDF_FILE,
    TRANSFORMER_DIR,
    LexiconMoodModel,
    TfidfMoodModel,
    TransformerMoodModel,
)
from stressbuddies.paths import MODELS, RESULTS

CHAT_FILE = Path(__file__).resolve().parents[1] / "src" / "stressbuddies" / "mood" / "study_chat_check.csv"
ENCODERS = {
    "Fine-tuned DistilBERT (English)": "distilbert-base-uncased",
    "Fine-tuned multilingual MiniLM": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
SERVED = "Fine-tuned multilingual MiniLM"  # serves 中文 and mixed messages too


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Majority:
    name = "Always 'okay' (majority class)"

    def predict_proba(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), len(STATES)))
        out[:, STATES.index("okay")] = 1.0
        return out


def with_fatigue_words(texts, states) -> list[str]:
    """The serving rule: fatigue words turn an 'okay' / 'motivated' reading into 'tired'."""
    return ["tired" if FATIGUE_WORDS.search(t) and s in ("okay", "motivated") else s
            for t, s in zip(texts, states, strict=True)]


def evaluate(name: str, model, test: pd.DataFrame, chat: pd.DataFrame, seconds: float,
             results: list, chat_preds: dict) -> np.ndarray:
    pred = np.asarray(STATES)[model.predict_proba(test["text"]).argmax(1)]
    f1 = f1_score(test["state"], pred, labels=STATES, average=None)
    chat_raw = list(np.asarray(STATES)[model.predict_proba(chat["text"]).argmax(1)])
    chat_final = with_fatigue_words(chat["text"], chat_raw)
    chat_preds[name] = chat_final
    ok = np.asarray(chat_final) == chat["state"].to_numpy()
    row = {"model": name, "test_accuracy": accuracy_score(test["state"], pred),
           "test_macro_f1": f1_score(test["state"], pred, labels=STATES, average="macro"),
           **{f"f1_{s}": v for s, v in zip(STATES, f1, strict=True)},
           "chat_accuracy_model_only": float(np.mean(np.asarray(chat_raw) == chat["state"].to_numpy())),
           "chat_accuracy": float(ok.mean()),
           **{f"chat_accuracy_{lang}": float(ok[(chat["lang"] == lang).to_numpy()].mean())
              for lang in ("en", "zh", "mixed")},
           "train_seconds": round(seconds, 1)}
    results.append(row)
    log(f"{name:<40s} test acc {row['test_accuracy']:.3f}  macro-F1 {row['test_macro_f1']:.3f} | "
        f"study chat {row['chat_accuracy']:.2f} (en {row['chat_accuracy_en']:.2f}, zh {row['chat_accuracy_zh']:.2f}, "
        f"mixed {row['chat_accuracy_mixed']:.2f})")
    return pred


def markdown_table(df: pd.DataFrame) -> str:
    head = ["Model", "Accuracy", "Macro-F1", *[f"F1 {s}" for s in STATES], "Study chat (all)",
            "en", "中文", "mixed", "Train (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = [r["model"], f"{r['test_accuracy']:.3f}", f"{r['test_macro_f1']:.3f}",
                 *[f"{r[f'f1_{s}']:.2f}" for s in STATES],
                 f"{r['chat_accuracy']:.2f}", f"{r['chat_accuracy_en']:.2f}", f"{r['chat_accuracy_zh']:.2f}",
                 f"{r['chat_accuracy_mixed']:.2f}", f"{r['train_seconds']:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which has no 中文
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3,000 training comments, 1 epoch, save nothing")
    args = ap.parse_args()
    save = not args.quick
    RESULTS.mkdir(parents=True, exist_ok=True)
    train, dev, test = (load_split(s) for s in ("train", "dev", "test"))
    if args.quick:
        train = train.sample(3000, random_state=0)
    chat = pd.read_csv(CHAT_FILE, encoding="utf-8")
    log(f"GoEmotions train {len(train):,} / dev {len(dev):,} / test {len(test):,}; study chat {len(chat)} messages")
    log("state shares (train): " + ", ".join(f"{s} {v:.1%}" for s, v in
                                             train["state"].value_counts(normalize=True).reindex(STATES).items()))
    results: list[dict] = []
    chat_preds: dict[str, list[str]] = {}
    preds = {}

    for model in (Majority(), LexiconMoodModel()):
        evaluate(model.name, model, test, chat, 0.0, results, chat_preds)

    t0 = time.time()
    tfidf = TfidfMoodModel().fit(train["text"], train["state"])
    evaluate(tfidf.name, tfidf, test, chat, time.time() - t0, results, chat_preds)
    if save:
        tfidf.save(MODELS / TFIDF_FILE)

    for name, encoder in ENCODERS.items():
        t0 = time.time()
        log(f"fine-tuning {encoder}")
        model = TransformerMoodModel(encoder).fit(train["text"], train["state"], dev["text"], dev["state"],
                                                  epochs=1 if args.quick else 4)
        preds[name] = evaluate(name, model, test, chat, time.time() - t0, results, chat_preds)
        if save and name == SERVED:
            model.save(MODELS / TRANSFORMER_DIR, metrics=results[-1])
        del model

    table = pd.DataFrame(results)
    suffix = "_quick" if args.quick else ""
    table.to_csv(RESULTS / f"mood_text_results{suffix}.csv", index=False)
    (RESULTS / f"mood_text_results{suffix}.md").write_text(markdown_table(table) + "\n", encoding="utf-8")
    print("\n" + markdown_table(table))
    if not save:
        return
    cm = pd.DataFrame(confusion_matrix(test["state"], preds[SERVED], labels=STATES),
                      index=pd.Index(STATES, name="true"), columns=STATES)
    cm.to_csv(RESULTS / "mood_text_confusion.csv")
    chat.assign(**{f"pred: {k}": v for k, v in chat_preds.items()}).to_csv(
        RESULTS / "mood_study_chat_predictions.csv", index=False, encoding="utf-8-sig")
    log(f"saved {MODELS / TRANSFORMER_DIR} and {MODELS / TFIDF_FILE}")


if __name__ == "__main__":
    main()
