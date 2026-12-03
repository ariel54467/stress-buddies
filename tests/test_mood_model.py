"""The trained chat-mood transformer (skipped until scripts/train_mood.py has saved it)."""

import numpy as np
import pytest

from stressbuddies.mood.states import STATES
from stressbuddies.mood.text_model import TRANSFORMER_DIR, TransformerMoodModel, analyze_text, load_mood_model
from stressbuddies.paths import MODELS


@pytest.fixture(scope="module")
def model():
    if not (MODELS / TRANSFORMER_DIR / "head.pt").exists():
        pytest.skip("run scripts/train_mood.py first")
    return load_mood_model(MODELS, device="cpu")


def test_served_model_is_the_transformer_and_outputs_probabilities(model):
    assert isinstance(model, TransformerMoodModel)
    p = model.predict_proba(["hello", "我好緊張"])
    assert p.shape == (2, len(STATES)) and np.allclose(p.sum(1), 1, atol=1e-5)


@pytest.mark.parametrize(("text", "state"), [
    ("I'm so excited, I finally get it!", "motivated"),
    ("I'm really nervous and scared about the exam tomorrow", "stressed"),
    ("This is so annoying, it makes no sense", "frustrated"),
    ("我好緊張，明天就要考試了，好害怕", "stressed"),
    ("太好了！我終於搞懂了，好開心", "motivated"),
])
def test_clear_messages_in_english_and_chinese(model, text, state):
    assert analyze_text(text, model)["state"] == state
