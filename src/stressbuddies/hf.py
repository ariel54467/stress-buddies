"""One lock for loading Hugging Face models in this process.

Loading two transformers at the same time (the API warms up the chat-mood model and the notes embedder in
two background threads) is not safe:
  * transformers' lazy imports can fail in the second thread ("cannot import name 'AutoModel'");
  * from_pretrained(dtype=...) sets torch's PROCESS-WIDE default dtype while it builds a model, so a layer
    built by the other thread at that moment gets the wrong dtype. A float16 GPU embedder with float32
    layers then crashed every PDF upload ("expected mat1 and mat2 to have the same dtype"), and the mood
    model picked up float16 layers.
Every import of transformers + model construction goes through HF_LOAD_LOCK. Running a loaded model needs
no lock.
"""

from __future__ import annotations

import threading

HF_LOAD_LOCK = threading.RLock()
