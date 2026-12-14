"""A route names the target region it drops, and the model that would keep it."""

import importlib.metadata
import importlib.util
import logging
from dataclasses import replace

import pytest

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB
from linguonnx.translate._capability import _registry_runnability

real_find = importlib.util.find_spec

ES_419 = "madlad400-3b-mt-es_419-int8"
ES_419_HINT = (f"{ES_419} (4945 MB) writes es-419, above the "
               f"{DEFAULT_MAX_MODEL_MB} MB size cap; pass max_model_mb=None")


@pytest.fixture(scope="module")
def tx():
    return load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                           oversize_fallback=False, count_cached_as_free=False)


@pytest.mark.parametrize("tgt, model, node, hint", [
    ("es-CO", "opus-mt-en-es-int8", "es", ES_419_HINT),
    ("es-419", "opus-mt-en-es-int8", "es", ES_419_HINT),
    ("es-MX", "opus-mt-en-es-int8", "es", ES_419_HINT),
    ("fr-CA", "opus-mt-en-fr-int8", "fr",
     "madlad400-3b-mt-int8 (4945 MB) writes fr-CA, above the "
     f"{DEFAULT_MAX_MODEL_MB} MB size cap; pass max_model_mb=None"),
    # No model writes de-AT or bn-IN, so there is nothing to name. The likely
    # regions of de and bn are DE and BD.
    ("de-AT", "opus-mt-en-de-int8", "de", ""),
    ("bn-IN", None, "bn", ""),
])
def test_dropped_region_is_named(tx, tgt, model, node, hint):
    route = tx.route("en", tgt)
    assert (route.tgt, route.requested_tgt, route.regional_hint) == (node, tgt, hint)
    if model:
        assert route.model_ids == (model,)


def test_en_gb_from_german_keeps_the_region(tx):
    # en maximizes to en-Latn-US, so en-GB is a dropped region.
    route = tx.route("de", "en-GB")
    assert (route.tgt, route.requested_tgt, route.regional_hint) == ("en", "en-GB", "")


@pytest.mark.parametrize("src, tgt", [
    ("en", "es"), ("en", "pt"), ("pt-PT", "pt-BR"),
    # pt maximizes to pt-Latn-BR, and en to en-Latn-US.
    ("en", "pt-BR"), ("de", "en-US"),
    # The desacordo converter writes the variety.
    ("en", "pt-PT"),
    # es maximizes to es-Latn-ES.
    ("en", "es-ES"),
])
def test_exact_request_has_no_requested_tgt(tx, src, tgt):
    route = tx.route(src, tgt)
    assert (route.requested_tgt, route.regional_hint) == (None, "")


def test_uncapped_uses_regional_model_and_still_names_colombia(tx):
    # es-CO resolves to the es-419 node; es-419 is not es-CO, so the request
    # still loses a region, but no larger model can keep it.
    route = tx.route("en", "es-CO", max_model_mb=None)
    assert (route.model_ids, route.tgt, route.requested_tgt, route.regional_hint) \
        == ((ES_419,), "es-419", "es-CO", "")
    exact = tx.route("en", "es-419", max_model_mb=None)
    assert (exact.model_ids, exact.tgt, exact.requested_tgt) \
        == ((ES_419,), "es-419", None)


def test_route_value_semantics_hold(tx):
    a, b = tx.route("en", "es-CO"), tx.route("en", "es-CO")
    assert a == b and hash(a) == hash(b)
    assert replace(a, requested_tgt=None, regional_hint="") == tx.route("en", "es")
    assert replace(a, requested_tgt=None, regional_hint="") != a


def test_str_is_unchanged_without_a_dropped_region(tx):
    assert str(tx.route("en", "es")) == (
        "[en->es, 1 hop(s), prefer=fewest_hops] en->es via "
        "opus-mt-en-es-int8 (dedicated, Apache-2.0)")
    assert str(tx.route("en", "es-CO")) == (
        "[en->es, 1 hop(s), prefer=fewest_hops, requested es-CO] en->es via "
        "opus-mt-en-es-int8 (dedicated, Apache-2.0)")


def test_zh_hant_is_exact():
    route = load_translator().route("en", "zh-Hant")
    assert (route.tgt, route.requested_tgt) == ("zh-Hant", None)


class _FakeModel:
    def translate(self, text, src, tgt, config=None, target_token=None):
        return text


def test_translate_warns_once_per_request_and_node(monkeypatch, caplog):
    monkeypatch.setattr("linguonnx.translate.TranslationModel",
                        lambda *a, **k: _FakeModel())
    tx = load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                         oversize_fallback=False, count_cached_as_free=False)
    with caplog.at_level(logging.WARNING, logger="linguonnx"):
        tx.translate("hi", src="en", tgt="es-CO")
        tx.translate("hi", src="en", tgt="es-CO")
        tx.translate("hi", src="en", tgt="es")
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    assert warnings == [f"'es-CO' is translated as 'es': {ES_419_HINT}"]


def test_translate_logs_a_region_no_model_writes_at_debug(monkeypatch, caplog):
    monkeypatch.setattr("linguonnx.translate.TranslationModel",
                        lambda *a, **k: _FakeModel())
    tx = load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                         oversize_fallback=False, count_cached_as_free=False)
    with caplog.at_level(logging.DEBUG, logger="linguonnx"):
        tx.translate("hi", src="en", tgt="de-AT")
        tx.translate("hi", src="en", tgt="de-AT")
    messages = [(r.levelno, r.getMessage()) for r in caplog.records
                if "is translated as" in r.getMessage()]
    assert messages == [(logging.DEBUG, "'de-AT' is translated as 'de'")]


@pytest.fixture
def no_rules_extra(monkeypatch):
    """Make the `rules` extra look uninstalled."""
    real_version = importlib.metadata.version
    hidden = {"desacordo-ortografico", "pt2barranquenho", "pt2mirandese"}

    def version(name):
        if name.lower().replace("_", "-") in hidden:
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None
                        if name == "desacordo_ortografico" else real_find(name, *a))
    _registry_runnability.cache_clear()
    yield
    _registry_runnability.cache_clear()


def test_missing_rules_extra_is_named_for_pt_pt(no_rules_extra):
    tx = load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                         oversize_fallback=False, count_cached_as_free=False)
    route = tx.route("en", "pt-PT")
    assert route.tgt == "pt" and route.requested_tgt == "pt-PT"
    assert route.regional_hint == ("install linguonnx[rules] to add the "
                                   "desacordo-pt-PT converter to pt-PT")
    exact = tx.route("en", "pt-BR")
    assert (exact.requested_tgt, exact.regional_hint) == (None, "")
