"""Rule-based conversion between the pt-PT and pt-BR varieties.

Offline against the committed registry. ``desacordo_ortografico`` comes from
the ``rules`` extra, which the ``test`` extra pulls in.
"""

import sys

import pytest
from desacordo_ortografico import convert_vocabulary

from linguonnx.translate import load_translator
from linguonnx.translate.graph import NoRouteError, _registry_runnability

TEXT = "Perdi o autocarro."


@pytest.fixture
def without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "desacordo_ortografico", None)
    _registry_runnability.cache_clear()
    yield
    _registry_runnability.cache_clear()


def test_pt_pt_to_pt_br_uses_only_the_reverse_converter():
    assert load_translator().route("pt-PT", "pt-BR").model_ids == ("desacordo-pt-BR",)


def test_pt_br_to_pt_pt_uses_only_the_converter():
    assert load_translator().route("pt-BR", "pt-PT").model_ids == ("desacordo-pt-PT",)


@pytest.mark.parametrize("src, tgt, routed", [
    ("fr-CA", "fr", True), ("fa-AF", "fa", True), ("nds-NL", "nds", True),
    ("sux-Xsux", "sux", True), ("pt-PT", "pt-AO", False), ("es-CO", "es", False),
])
def test_other_variety_requests_are_as_before(src, tgt, routed):
    translator = load_translator(max_model_mb=None)
    if routed:
        assert translator.route(src, tgt).hops
    else:
        with pytest.raises(NoRouteError, match="^no route from"):
            translator.route(src, tgt)


def test_en_to_pt_br_keeps_the_brazilian_target_token():
    translator = load_translator()
    route = translator.route("en", "pt-BR")
    assert [(h.model_id, h.src, h.tgt) for h in route.hops] \
        == [("opus-mt-en-pt-int8", "en", "pt")]
    assert translator.target_token("opus-mt-en-pt-int8", "pt-BR") == ">>pob<<"


def test_en_to_pt_pt_appends_only_the_pt_pt_converter():
    assert load_translator().route("en", "pt-PT").model_ids \
        == ("opus-mt-en-pt-int8", "desacordo-pt-PT")


def test_pt_pt_to_pt_br_translation_equals_the_converter():
    expected = convert_vocabulary(TEXT, "pt-PT", "pt-BR")
    assert expected != TEXT
    assert load_translator().translate(TEXT, "pt-PT", "pt-BR") == expected


def test_without_the_package_the_error_names_the_extra(without_package):
    with pytest.raises(NoRouteError, match=r"linguonnx\[rules\]"):
        load_translator().route("pt-PT", "pt-BR")


@pytest.mark.parametrize("src, tgt", [("pt-PT", "pt-PT"), ("pt-BR", "pt-PT"), ("pt", "pt"), ("pt", "pt-PT")])
def test_without_the_package_other_same_language_requests_are_as_before(without_package, src, tgt):
    with pytest.raises(NoRouteError, match="^source and target are the same language"):
        load_translator().route(src, tgt)


BARE_PT_MESSAGE = "source and target are the same language ('pt'); nothing to translate"


@pytest.mark.parametrize("src", ["pt-PT", "pt-BR"])
def test_regional_portuguese_to_bare_pt_is_one_same_language_error(src):
    with pytest.raises(NoRouteError) as raised:
        load_translator().route(src, "pt")
    assert str(raised.value) == BARE_PT_MESSAGE


def test_pt_to_pt_br_message_is_unchanged():
    with pytest.raises(NoRouteError) as raised:
        load_translator().route("pt", "pt-BR")
    assert str(raised.value) == BARE_PT_MESSAGE


def test_pt_to_pt_pt_still_routes():
    assert load_translator().route("pt", "pt-PT").model_ids == ("desacordo-pt-PT",)


@pytest.mark.parametrize("src, tgt, models", [
    ("fr-CA", "fr", ("madlad400-3b-mt-int8",)),
    ("pt-PT", "pt-BR", ("desacordo-pt-BR",)),
    ("pt-BR", "pt-PT", ("desacordo-pt-PT",)),
])
def test_neighbouring_requests_keep_their_routes(src, tgt, models):
    assert load_translator().route(src, tgt).model_ids == models


def test_other_regional_to_bare_without_route_keeps_its_message():
    with pytest.raises(NoRouteError, match=r"^no route from 'es-CO' to 'es' within 2 hop\(s\)"):
        load_translator().route("es-CO", "es")
