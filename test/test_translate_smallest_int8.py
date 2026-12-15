"""End to end: the three smallest int8 translation models download and translate.

The scheduled registry check runs this file. The models come from the committed
registry, so a smaller model that joins it is covered without a test change.
"""

import pytest

from linguonnx import model_manager
from linguonnx.translate.models import load_model

TRANSLATE = model_manager.list_models(kind="translate")

pytestmark = pytest.mark.network

SENTENCES = {
    "es": "La biblioteca abre a las nueve de la mañana.",
    "gl": "A biblioteca abre ás nove da mañá.",
    "pt": "A biblioteca abre às nove da manhã.",
    "en": "The library opens at nine in the morning.",
}

SMALLEST_INT8 = sorted(
    (model_id for model_id, entry in TRANSLATE.items()
     if entry.get("precision") == "int8" and entry["arch"] != "rules" and "size_mb" in entry),
    key=lambda model_id: (TRANSLATE[model_id]["size_mb"], model_id))[:3]


def test_three_models_are_selected():
    assert len(SMALLEST_INT8) == 3


@pytest.mark.parametrize("model_id", SMALLEST_INT8)
def test_the_model_translates_a_short_sentence(model_id):
    src, tgt = TRANSLATE[model_id]["pair"]
    text = SENTENCES[src]
    out = load_model(model_id).translate(text, src, tgt)
    assert out.strip()
    assert out != text
