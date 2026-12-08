"""``load_translator`` takes only ``models`` by position, and ``Translator``
refuses decode keywords next to ``generation=``."""
import pytest

from linguonnx.model_manager import list_models
from linguonnx.translate import GenerationConfig, Translator, load_translator

OPUS = "opus-mt-pt-en-int8"
DECODE = {"num_beams": 1, "max_new_tokens": 64, "length_penalty": 0.5,
          "no_repeat_ngram_size": 3}


def test_load_translator_refuses_a_second_positional_argument():
    with pytest.raises(TypeError, match="positional"):
        load_translator([OPUS], OPUS)


@pytest.mark.parametrize("name", sorted(DECODE))
def test_translator_refuses_decode_keyword_with_generation(name):
    entries = {OPUS: list_models(kind="translate")[OPUS]}
    with pytest.raises(TypeError, match=name):
        Translator(entries, generation=GenerationConfig(),
                   **{name: DECODE[name]})


def test_translator_decode_keywords_alone_still_apply():
    entries = {OPUS: list_models(kind="translate")[OPUS]}
    tx = Translator(entries, **DECODE)
    assert tx.generation == GenerationConfig(**DECODE)
    assert Translator(entries).generation == GenerationConfig()
