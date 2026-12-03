"""Regression test: the API warms up the chat-mood transformer and the notes embedder in two background
threads at start-up. Loading them at the same time used to break both: transformers' lazy import failed
("cannot import name 'AutoModel'"), and from_pretrained's process-wide default dtype leaked between the
float32 mood model and the float16 GPU embedder, so every PDF upload crashed with
"expected mat1 and mat2 to have the same dtype". Skipped when the trained / downloaded models are missing."""

import json
import threading

import pytest

from stressbuddies.mood.text_model import TRANSFORMER_DIR, load_mood_model
from stressbuddies.notes.embed import is_downloaded, load_embedder
from stressbuddies.paths import MODELS

CONFIG = MODELS / "notes_retrieval.json"
SERVED = json.loads(CONFIG.read_text(encoding="utf-8"))["embedder"] if CONFIG.exists() else None
pytestmark = pytest.mark.skipif(
    SERVED is None or SERVED == "hashing" or not is_downloaded(SERVED)
    or not (MODELS / TRANSFORMER_DIR / "head.pt").exists(),
    reason="needs the trained mood transformer and the downloaded notes embedder")


def test_concurrent_warm_ups_load_working_models():
    import torch

    from stressbuddies.notes import embed

    embed._CACHE.clear()  # force a real load, like a fresh server
    loaded, errors = {}, []

    def run(name, fn):
        try:
            loaded[name] = fn()
        except Exception as exc:
            errors.append(f"{name}: {exc!r}")

    threads = [threading.Thread(target=run, args=("mood", lambda: load_mood_model(MODELS, kind="transformer"))),
               threading.Thread(target=run, args=("notes", lambda: load_embedder(SERVED, "auto")))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors

    for name, model in (("mood", loaded["mood"].net_), ("notes", loaded["notes"].model)):
        dtypes = {p.dtype for p in model.parameters()}
        assert len(dtypes) == 1, f"{name} model has mixed dtypes {dtypes}"
    assert next(loaded["mood"].net_.parameters()).dtype == torch.float32
    # and both actually run
    vec = loaded["notes"].embed_passages(["Slew rate: the maximum rate of change of the output voltage"])
    assert vec.shape == (1, loaded["notes"].dim)
    assert loaded["mood"].predict_proba(["so tired today"]).shape[0] == 1
