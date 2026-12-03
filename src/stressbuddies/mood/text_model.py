"""Chat text -> mood state (M5b). Three models behind one interface, best one first:

    TransformerMoodModel  a small pretrained transformer fine-tuned on GoEmotions (5 states).
                          The served one is multilingual, so 中文 and mixed messages work too.
    TfidfMoodModel        word + character n-grams and logistic regression (the classic baseline)
    LexiconMoodModel      a short keyword list (English + 中文); needs no training, so the API
                          always has something even on a fresh clone

predict_proba(texts) -> array [n_texts, 5] in STATES order. analyze_text() adds the fatigue word list
(GoEmotions has no "tired" label) and the separate distress check from mood.safety.
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from stressbuddies.hf import HF_LOAD_LOCK
from stressbuddies.mood.safety import check_distress
from stressbuddies.mood.states import FATIGUE_WORDS, PRIORITY, STATES

STATE_INDEX = {s: i for i, s in enumerate(STATES)}
TRANSFORMER_DIR = "mood_text"
TFIDF_FILE = "mood_tfidf.joblib"


def class_weights(states, power: float = 0.5) -> np.ndarray:
    """1 / frequency^power, scaled to mean 1 (power 0.5 = square root: rare states count more)."""
    freq = np.bincount([STATE_INDEX[s] for s in states], minlength=len(STATES)) / len(states)
    w = 1.0 / np.maximum(freq, 1e-6) ** power
    return w / w.mean()


# ----------------------------------------------------------------------------- keyword rules
class LexiconMoodModel:
    name = "Keyword rules (English + 中文)"
    kind = "lexicon"
    RULES: ClassVar[dict[str, re.Pattern]] = {
        "stressed": re.compile(r"\b(?:anxious|anxiety|nervous|panic\w*|freak\w* out|scared|worried|stress\w*|"
                               r"pressure|afraid)\b|緊張|紧张|焦慮|焦虑|壓力|压力|擔心|担心|害怕|好怕|慌", re.I),
        "frustrated": re.compile(r"\b(?:annoy\w*|ugh+|stuck|confus\w*|don'?t get|makes no sense|stupid|hate|"
                                 r"so done|tired of|wrong again)\b"
                                 r"|煩|烦|氣死|气死|看不懂|卡住|搞不懂|討厭|讨厌|又錯|又错", re.I),
        "tired": FATIGUE_WORDS,
        "motivated": re.compile(r"\b(?:let'?s go|finally|pumped|excited|great|love|fun|can'?t wait|confident|"
                                r"nailed|motivat\w*)\b|開心|开心|有信心|超爽|挑戰|挑战|讚|赞|好棒", re.I),
    }

    def predict_proba(self, texts) -> np.ndarray:
        out = np.full((len(texts), len(STATES)), 0.05)
        for i, t in enumerate(texts):
            state = next((s for s in PRIORITY if s != "okay" and self.RULES[s].search(t)), "okay")
            out[i, STATE_INDEX[state]] = 0.8
        return out


# ----------------------------------------------------------------------------- TF-IDF baseline
class TfidfMoodModel:
    name = "TF-IDF + logistic regression"
    kind = "tfidf"

    def __init__(self, C: float = 2.0):
        self.C = C

    def fit(self, texts, states) -> TfidfMoodModel:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, make_pipeline

        features = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
        ])
        weights = dict(zip(STATES, class_weights(states), strict=True))
        self.pipe_ = make_pipeline(features, LogisticRegression(C=self.C, class_weight=weights, max_iter=3000))
        self.pipe_.fit(list(texts), list(states))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        p = self.pipe_.predict_proba(list(texts))
        order = [list(self.pipe_.classes_).index(s) for s in STATES]
        return p[:, order]

    def save(self, path: Path) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> TfidfMoodModel:
        import joblib
        return joblib.load(path)


# ----------------------------------------------------------------------------- transformer
def _classifier(encoder, n_labels: int, dropout: float = 0.1):
    from torch import nn

    class Classifier(nn.Module):
        """Pretrained encoder -> mean of the token vectors -> linear layer over the 5 states."""

        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(encoder.config.hidden_size, n_labels)

        def forward(self, input_ids, attention_mask, **_):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return self.head(self.drop(pooled))

    return Classifier()


class TransformerMoodModel:
    kind = "transformer"

    def __init__(self, encoder_name: str, max_len: int = 64, device: str | None = None):
        import torch
        self.encoder_name, self.max_len = encoder_name, max_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"Fine-tuned {encoder_name.split('/')[-1]}"

    def _build(self, encoder_path: str):
        import torch
        with HF_LOAD_LOCK:  # see stressbuddies/hf.py
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer_ = AutoTokenizer.from_pretrained(encoder_path)
            encoder = AutoModel.from_pretrained(encoder_path, dtype=torch.float32)
            self.net_ = _classifier(encoder, len(STATES)).to(device=self.device, dtype=torch.float32)

    def _batch(self, texts):
        enc = self.tokenizer_(list(texts), padding=True, truncation=True, max_length=self.max_len,
                              return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}

    def fit(self, train_texts, train_states, dev_texts, dev_states, epochs: int = 4, lr: float = 5e-5,
            batch_size: int = 64, seed: int = 0, verbose: bool = True) -> TransformerMoodModel:
        import torch
        from sklearn.metrics import f1_score

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self._build(self.encoder_name)
        texts = np.asarray(train_texts, dtype=object)
        y = torch.tensor([STATE_INDEX[s] for s in train_states], device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights(train_states), dtype=torch.float32, device=self.device))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * int(np.ceil(len(texts) / batch_size))
        warmup = max(1, int(0.06 * steps))  # linear warm-up, then linear decay to 0
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup))))
        use_amp = self.device == "cuda"
        best, self.history_ = (-1.0, None), []
        for epoch in range(epochs):
            self.net_.train()
            t0, perm, total = time.time(), rng.permutation(len(texts)), 0.0
            for i in range(0, len(texts), batch_size):
                idx = perm[i:i + batch_size]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = self.net_(**self._batch(texts[idx]))
                loss = loss_fn(logits.float(), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            pred = self.predict_proba(dev_texts).argmax(1)
            f1 = f1_score([STATE_INDEX[s] for s in dev_states], pred, average="macro")
            self.history_.append({"epoch": epoch + 1, "train_loss": total / len(texts), "dev_macro_f1": f1,
                                  "seconds": round(time.time() - t0, 1)})
            if verbose:
                print(f"  epoch {epoch + 1}: train loss {total / len(texts):.4f}  dev macro-F1 {f1:.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if f1 > best[0]:
                best = (f1, {k: v.detach().to("cpu", copy=True) for k, v in self.net_.state_dict().items()})
        self.net_.load_state_dict(best[1])
        self.best_dev_macro_f1_ = best[0]
        return self

    def predict_proba(self, texts, batch_size: int = 128) -> np.ndarray:
        import torch
        self.net_.eval()
        texts = list(texts)
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.net_(**self._batch(texts[i:i + batch_size]))
                out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(STATES)))

    def save(self, out_dir: Path, metrics: dict | None = None) -> None:
        import torch
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        encoder = copy.deepcopy(self.net_.encoder).to("cpu").half()  # fp16 on disk: half the size
        encoder.save_pretrained(out_dir / "encoder")
        self.tokenizer_.save_pretrained(out_dir / "encoder")
        torch.save(self.net_.head.state_dict(), out_dir / "head.pt")
        (out_dir / "meta.json").write_text(json.dumps(
            {"encoder_name": self.encoder_name, "states": STATES, "max_len": self.max_len,
             "best_dev_macro_f1": getattr(self, "best_dev_macro_f1_", None), "history": getattr(self, "history_", []),
             "metrics": metrics or {}}, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: Path, device: str = "cpu") -> TransformerMoodModel:
        import torch
        out_dir = Path(out_dir)
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        m = cls(meta["encoder_name"], max_len=meta["max_len"], device=device)
        with HF_LOAD_LOCK:  # see stressbuddies/hf.py: the classifier head is built with torch's default dtype
            from transformers import AutoModel, AutoTokenizer
            m.tokenizer_ = AutoTokenizer.from_pretrained(out_dir / "encoder")
            encoder = AutoModel.from_pretrained(out_dir / "encoder", dtype=torch.float32)
            m.net_ = _classifier(encoder, len(STATES)).to(device=device, dtype=torch.float32)
        m.net_.head.load_state_dict(torch.load(out_dir / "head.pt", map_location=device))
        m.net_.eval()
        m.meta = meta
        return m


# ----------------------------------------------------------------------------- serving helpers
def available_mood_model(models_dir: Path, kind: str = "auto") -> str:
    """Which text model load_mood_model would use, without loading it."""
    models_dir = Path(models_dir)
    if kind in ("auto", "transformer") and (models_dir / TRANSFORMER_DIR / "head.pt").exists():
        return "transformer"
    if kind in ("auto", "transformer", "tfidf") and (models_dir / TFIDF_FILE).exists():
        return "tfidf"
    return "lexicon"


def load_mood_model(models_dir: Path, device: str = "cpu", kind: str = "auto"):
    """Best available text model: fine-tuned transformer -> TF-IDF -> keyword rules.
    kind="tfidf" / "lexicon" caps the choice (e.g. fast tests); "auto" takes the best there is."""
    models_dir = Path(models_dir)
    choice = available_mood_model(models_dir, kind)
    if choice == "transformer":
        try:
            return TransformerMoodModel.load(models_dir / TRANSFORMER_DIR, device=device)
        except ImportError:  # transformers not installed -> fall through
            choice = "tfidf" if (models_dir / TFIDF_FILE).exists() else "lexicon"
    if choice == "tfidf":
        return TfidfMoodModel.load(models_dir / TFIDF_FILE)
    return LexiconMoodModel()


def analyze_text(text: str, model) -> dict:
    """One chat message -> mood state + probabilities + the separate distress check."""
    probs = model.predict_proba([text])[0]
    state = STATES[int(np.argmax(probs))]
    fatigue = bool(FATIGUE_WORDS.search(text))
    if fatigue and state in ("okay", "motivated"):  # GoEmotions has no fatigue label
        state = "tired"
    distress = check_distress(text)
    return {"state": state, "probabilities": {s: float(p) for s, p in zip(STATES, probs, strict=True)},
            "fatigue_words": fatigue, "distress": distress.flagged, "distress_matches": distress.matched,
            "model": getattr(model, "name", type(model).__name__)}
