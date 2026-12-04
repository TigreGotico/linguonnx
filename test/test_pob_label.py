"""The Marian label `pob` is Brazilian Portuguese: it maps to the `pt-BR` node.

`pob` is no registered language subtag. Read as a language it made a node
of its own, and it logged a warning at every load.
"""
import logging

import pytest

from linguonnx import load_translator
from linguonnx.detect import labels

GROUP_MODELS = ("opus-mt-tc-big-itc-itc", "opus-mt-tc-big-itc-itc-int8")


@pytest.fixture(scope="module")
def translator():
    return load_translator(precision=None)


def test_pob_label_is_pt_br(caplog):
    labels._WARNED_UNKNOWN.discard("pob")
    with caplog.at_level(logging.WARNING, logger=labels.LOG.name):
        assert labels.to_bcp47("pob") == "pt-BR"
    assert caplog.records == []


@pytest.mark.parametrize("model_id", GROUP_MODELS)
def test_group_model_keeps_pob_token_under_pt_br(translator, model_id):
    native = translator._entries[model_id]["native_codes"]
    assert native["pt-BR"] == "pob"
    assert native["pt"] == "por"
    assert "pob" not in native
    languages = translator._entries[model_id]["languages"]
    assert "pt-BR" not in languages
    assert "pob" not in languages


def test_pt_br_source_stays_on_the_dedicated_model(translator):
    assert [(h.model_id, h.src, h.tgt) for h in translator.route("pt-BR", "en").hops] \
        == [("opus-mt-pt-en-int8", "pt", "en")]


@pytest.mark.parametrize("tgt, token", [
    ("pt-BR", ">>pob<<"), ("pt-AO", ">>por<<"), ("pt", ">>por<<")])
def test_en_to_pt_route_token(translator, tgt, token):
    route = translator.route("en", tgt)
    assert [h.model_id for h in route.hops] == ["opus-mt-en-pt-int8"]
    assert translator.target_token(route.hops[-1].model_id, tgt) == token


def test_en_to_pt_pt_keeps_por_and_adds_the_converter(translator):
    route = translator.route("en", "pt-PT")
    assert [h.model_id for h in route.hops] == ["opus-mt-en-pt-int8", "desacordo-pt-PT"]
    assert translator.target_token("opus-mt-en-pt-int8", "pt-PT") == ">>por<<"
