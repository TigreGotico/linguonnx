"""A route names the source variety it reads as a less specific tag."""

import pytest

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB


@pytest.fixture(scope="module")
def tx():
    return load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                           oversize_fallback=False, count_cached_as_free=False)


@pytest.mark.parametrize("src, node", [
    ("pt-PT", "pt"), ("es-CO", "es"), ("es-419", "es"), ("es-MX", "es"),
])
def test_dropped_source_region_is_named(tx, src, node):
    route = tx.route(src, "en")
    assert (route.src, route.hops[0].src, route.requested_src) == (node, node, src)
    assert route.requested_tgt is None


@pytest.mark.parametrize("src", ["pt", "pt-BR", "es", "en"])
def test_exact_source_has_no_requested_src(tx, src):
    tgt = "fr" if src == "en" else "en"
    assert tx.route(src, tgt).requested_src is None


def test_source_variety_model_serves_the_source(tx):
    route = tx.route("sr-Latn", "en")
    assert (route.src, route.requested_src) == ("sr-Latn", None)


def test_variety_converter_serves_the_source(tx):
    route = tx.route("pt-PT", "pt-BR")
    assert (route.src, route.requested_src) == ("pt-PT", None)


def test_both_sides_are_reported(tx):
    route = tx.route("pt-PT", "es-CO")
    assert (route.requested_src, route.requested_tgt) == ("pt-PT", "es-CO")
