"""The rule translators to Mirandese and Barranquenho read European Portuguese.

A route that ends in one of them puts the ``desacordo-pt-PT`` converter in
front of it, unless the text is known to be pt-PT. Offline against the
committed registry; the ``rules`` extra comes with the ``test`` extra.
"""

import sys

import pt2barranquenho
import pt2mirandese
import pytest
from desacordo_ortografico import convert_vocabulary

from linguonnx.model_manager import list_models
from linguonnx.translate import load_translator
from linguonnx.translate.graph import _registry_runnability
from linguonnx.translate.models import capability_from_entry

CONVERTER = "desacordo-pt-PT"
TRANSLATORS = [("mwl", "pt2mirandese", pt2mirandese),
               ("ext-PT-x-barranco", "pt2barranquenho", pt2barranquenho)]
TARGETS = [(tgt, model) for tgt, model, _ in TRANSLATORS]
BRAZILIAN = "Comprei um sorvete no banheiro."
#: European sentences from benchmarks/pt_variant/results.tsv (class PT).
EUROPEAN = ["Perdemos o autocarro esta manhã.", "O comboio parte ao meio-dia.",
            "O meu telemóvel está sem bateria.", "O frigorífico está vazio.",
            "A nossa equipa venceu o jogo.", "Onde está a casa de banho?",
            "Estou a beber café.", "O camião está a bloquear a estrada.",
            "Ele usa ténis.", "Ele está à minha espera."]


@pytest.fixture
def without_converter(monkeypatch):
    monkeypatch.setitem(sys.modules, "desacordo_ortografico", None)
    _registry_runnability.cache_clear()
    yield
    _registry_runnability.cache_clear()


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_the_registry_states_the_input_variety(tgt, model):
    entry = list_models(kind="translate")[model]
    assert capability_from_entry(entry).source_variety == "pt-PT"


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_english_gets_the_converter_before_the_rule_translator(tgt, model):
    route = load_translator().route("en", tgt)
    assert route.model_ids == ("opus-mt-en-pt-int8", CONVERTER, model)
    assert (route.src, route.tgt, route.requested_tgt) == ("en", tgt, None)


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_the_converter_is_outside_the_hop_count(tgt, model):
    route = load_translator().route("en", tgt, max_hops=2)
    assert route.model_ids == ("opus-mt-en-pt-int8", CONVERTER, model)


@pytest.mark.parametrize("src", ["pt-BR", "pt"])
@pytest.mark.parametrize("tgt, model", TARGETS)
def test_brazilian_or_unknown_portuguese_is_converted(src, tgt, model):
    assert load_translator().route(src, tgt).model_ids == (CONVERTER, model)


@pytest.mark.parametrize("src", ["pt-PT", "pt-Latn-PT"])
@pytest.mark.parametrize("tgt, model", TARGETS)
def test_european_portuguese_is_not_converted(src, tgt, model):
    assert load_translator().route(src, tgt).model_ids == (model,)


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_every_listed_route_converts_once(tgt, model):
    for route in load_translator().routes("en", tgt):
        if route.model_ids[-1] == model:
            assert route.model_ids.count(CONVERTER) == 1
            assert route.model_ids[-2] == CONVERTER


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_converted_text_is_not_converted_again(tgt, model):
    translator = load_translator()
    graph = translator.graph
    route = translator.route("en", tgt)
    assert graph._convert_input(route, "en", graph._resolve(None, None)) == route


def test_the_converter_leaves_european_text_alone():
    assert [convert_vocabulary(s, "pt-BR", "pt-PT") for s in EUROPEAN] == EUROPEAN


@pytest.mark.parametrize("tgt, model, package", TRANSLATORS)
def test_brazilian_text_reaches_the_translator_in_european_words(tgt, model, package):
    out = load_translator().translate(BRAZILIAN, "pt-BR", tgt)
    assert out == package.translate(convert_vocabulary(BRAZILIAN, "pt-BR", "pt-PT"))
    assert out != package.translate(BRAZILIAN)


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_without_the_converter_the_route_is_as_before(without_converter, tgt,
                                                      model, caplog):
    translator = load_translator()
    with caplog.at_level("INFO", logger="linguonnx"):
        assert translator.route("pt-BR", tgt).model_ids == (model,)
        assert translator.route("en", tgt).model_ids == ("opus-mt-en-pt-int8", model)
    assert caplog.records == []


@pytest.mark.parametrize("tgt, model", TARGETS)
def test_a_pinned_model_is_not_converted(tgt, model):
    assert load_translator(model=model).route("pt-BR", tgt).model_ids == (model,)
    translator = load_translator(models=["opus-mt-en-pt-int8", model])
    assert translator.route("en", tgt).model_ids == ("opus-mt-en-pt-int8", model)
