"""A pt-BR request selects the Brazilian target token on a model that has one.

`Helsinki-NLP/opus-mt-tc-big-en-pt` carries `>>pob<<` (Brazilian) and `>>por<<`
(European) in its vocabulary. The registry records `>>por<<` as the entry's
`target_token` and `>>pob<<` under `regional_target_tokens["pt-BR"]`.
Nothing here loads a model.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from linguonnx import model_manager
from linguonnx.translate import NoRouteError, load_translator
from linguonnx.translate.graph import normalize_tag
from linguonnx.translate.models import capability_from_entry

SYNC_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "sync_registry.py"
EN_PT = ("opus-mt-en-pt", "opus-mt-en-pt-int8")


@pytest.fixture(scope="module")
def translator():
    return load_translator()


class _Recorder:
    def __init__(self, log, model_id):
        self.log, self.model_id = log, model_id

    def translate(self, text, src, tgt, config=None, target_token=None):
        self.log.append((self.model_id, src, tgt, target_token))
        return text


@pytest.fixture(scope="module")
def full_translator():
    return load_translator(precision=None)


@pytest.fixture
def recorded(translator, monkeypatch):
    log = []
    monkeypatch.setattr(translator, "model",
                        lambda model_id: _Recorder(log, model_id))
    return log


@pytest.mark.parametrize("model_id", EN_PT)
@pytest.mark.parametrize("tgt", ["pt-BR", "pt_br", "pt-Latn-BR"])
def test_a_brazilian_tag_selects_pob(full_translator, model_id, tgt):
    assert full_translator.target_token(model_id, tgt) == ">>pob<<"


@pytest.mark.parametrize("model_id", EN_PT)
@pytest.mark.parametrize("tgt", ["pt", "pt-PT", "pt-AO"])
def test_other_portuguese_tags_keep_por(full_translator, model_id, tgt):
    assert full_translator.target_token(model_id, tgt) == ">>por<<"


@pytest.mark.parametrize("model_id", ["opus-mt-en-es-int8", "opus-mt-en-ar-int8"])
def test_an_entry_without_the_field_returns_its_plain_token(translator, model_id):
    entry = translator._entries[model_id]
    assert translator.target_token(model_id, "es-MX") == entry.get("target_token")


def test_the_route_is_unchanged(translator):
    route = translator.route("en", "pt-BR")
    assert [(h.model_id, h.tgt) for h in route.hops] == [
        ("opus-mt-en-pt-int8", "pt")]


def test_translate_passes_pob_for_pt_br(translator, recorded):
    translator.translate("x", src="en", tgt="pt-BR")
    assert recorded == [("opus-mt-en-pt-int8", "en", "pt", ">>pob<<")]


@pytest.mark.parametrize("tgt", ["pt", "pt-AO"])
def test_translate_keeps_por_for_other_tags(translator, recorded, tgt):
    translator.translate("x", src="en", tgt=tgt)
    assert recorded[0][3] == ">>por<<"


def test_a_pt_pt_request_leaves_the_token_to_the_model(translator, recorded):
    # The converter is the last hop, so the model reads `>>por<<` from its entry.
    translator.translate("x", src="en", tgt="pt-PT")
    assert recorded == [("opus-mt-en-pt-int8", "en", "pt", None),
                        ("desacordo-pt-PT", "pt", "pt-PT", None)]
    assert translator._entries["opus-mt-en-pt-int8"]["target_token"] == ">>por<<"


def test_an_explicit_token_wins(translator, recorded):
    translator.translate("x", src="en", tgt="pt-BR", target_token=">>por<<")
    assert recorded[0][3] == ">>por<<"


def test_a_pinned_model_with_tgt_uses_the_regional_token(full_translator,
                                                         monkeypatch):
    log = []
    monkeypatch.setattr(full_translator, "model",
                        lambda model_id: _Recorder(log, model_id))
    monkeypatch.setattr(full_translator, "_pinned_route",
                        lambda m, s, t: full_translator.route("en", "pt"))
    full_translator.translate("x", src="en", tgt="pt-BR", model="opus-mt-en-pt")
    assert log[0][3] == ">>pob<<"


def test_only_the_last_hop_gets_the_regional_token(translator, recorded,
                                                   monkeypatch):
    first = translator.route("en", "es").hops[0]
    last = translator.route("en", "pt-BR").hops[0]
    two_hops = type(translator.route("en", "pt-BR"))(
        "en", "pt", (first, last))
    monkeypatch.setattr(translator, "route", lambda *a, **k: two_hops)
    translator.translate("x", src="en", tgt="pt-BR")
    assert [r[3] for r in recorded] == [first_token(translator, first),
                                        ">>pob<<"]


def first_token(translator, hop):
    return translator._entries[hop.model_id].get("target_token")


def test_no_hop_token_changes_for_a_route_object(translator, recorded):
    route = translator.route("en", "pt-BR")
    translator.translate("x", route=route)
    assert recorded[0][3] is None


def test_regional_tokens_are_well_formed():
    for model_id, entry in model_manager.list_models(kind="translate").items():
        for tag, token in entry.get("regional_target_tokens", {}).items():
            assert normalize_tag(tag) == tag, model_id
            assert tag.split("-")[0] == entry["pair"][1], model_id
            assert token != entry["target_token"], model_id


def test_the_generator_records_pob_from_the_vocab(monkeypatch):
    spec = importlib.util.spec_from_file_location("sync_registry", SYNC_SCRIPT)
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    vocab = {"<pad>": 0, ">>pob<<": 1, ">>por<<": 2}
    monkeypatch.setattr(sync, "raw_file", lambda repo, path: json.dumps(vocab))
    assert sync._pair_regional_target_tokens(
        "x/y", ["vocab.json"], "pt") == {"pt-BR": ">>pob<<"}
    assert sync._pair_regional_target_tokens("x/y", ["vocab.json"], "es") == {}
    monkeypatch.setattr(sync, "raw_file",
                        lambda repo, path: json.dumps({">>por<<": 1}))
    assert sync._pair_regional_target_tokens("x/y", ["vocab.json"], "pt") == {}


ITC = "opus-mt-tc-big-itc-itc-int8"


class _Loaded(_Recorder):
    """A model that is not downloaded: the registry entry and its capability."""

    def __init__(self, log, model_id, entries):
        super().__init__(log, model_id)
        self.entry = entries[model_id]
        self.capability = capability_from_entry(self.entry, entries)


@pytest.mark.parametrize("tgt,token", [("pt-BR", ">>pob<<"), ("pt", ">>por<<"),
                                       ("pt-PT", None), ("es", ">>spa<<")])
def test_a_group_model_builds_the_token_of_a_region_it_names(translator, tgt,
                                                             token):
    assert translator.target_token(ITC, tgt) == token


def test_a_pinned_group_model_writes_brazilian_portuguese(translator,
                                                          monkeypatch):
    log = []
    monkeypatch.setattr(translator, "model",
                        lambda model_id: _Loaded(log, model_id,
                                                 translator._entries))
    _, used = translator.translate("x", src="it", tgt="pt-BR", model=ITC,
                                   return_route=True)
    assert log == [(ITC, "it", "pt", ">>pob<<")]
    assert (used.src, used.tgt) == ("it", "pt")


def test_a_pinned_group_model_refuses_a_region_it_does_not_name(translator,
                                                                monkeypatch):
    monkeypatch.setattr(translator, "model",
                        lambda model_id: _Loaded([], model_id,
                                                 translator._entries))
    with pytest.raises(NoRouteError, match="does not cover 'it' -> 'pt-AO'"):
        translator.translate("x", src="it", tgt="pt-AO", model=ITC)


@pytest.mark.parametrize("model_id,src,tgt,token", [
    ("nllb-600M", "en", "ks-Deva", None),
    ("nllb-600M", "en", "fa-AF", None),
    ("madlad400-3b-mt", "en", "zh-Hant", None),
    ("madlad400-3b-mt", "en", "fr-CA", None),
    ("indictrans2-en-indic-1B", "en", "sd-Deva", None),
    ("opus-mt-tc-big-itc-itc", "it", "la-Grek", ">>lat_Grek<<"),
])
def test_a_pinned_model_keeps_a_script_or_region_node(monkeypatch, model_id,
                                                      src, tgt, token):
    everything = load_translator(precision=None, include_noncommercial=True)
    log = []
    monkeypatch.setattr(everything, "model",
                        lambda model_id: _Loaded(log, model_id,
                                                 everything._entries))
    _, used = everything.translate("x", src=src, tgt=tgt, model=model_id,
                                   return_route=True)
    assert log == [(model_id, src, tgt, token)]
    assert used.tgt == tgt


def test_a_pinned_group_model_refuses_the_same_tag_on_both_sides(translator,
                                                                 monkeypatch):
    full = load_translator(precision=None)
    monkeypatch.setattr(full, "model",
                        lambda model_id: _Loaded([], model_id, full._entries))
    with pytest.raises(NoRouteError):
        full.translate("x", src="la-Grek", tgt="la-Grek",
                       model="opus-mt-tc-big-itc-itc")
