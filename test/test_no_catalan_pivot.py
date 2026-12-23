"""Catalan is a pivot only when no other pivot reaches the target as cheaply in hops."""
import pytest

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB
from linguonnx.translate.graph import Capability, TranslationGraph


@pytest.fixture(scope="module")
def translator():
    return load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                           oversize_fallback=True, count_cached_as_free=False)


@pytest.mark.parametrize("src,tgt", [
    ("de", "mwl"), ("mwl", "de"), ("mwl", "hi"), ("mwl", "cs"),
    ("an", "en"), ("ext", "hi"), ("la", "de"), ("wa", "hi"),
])
def test_non_catalan_pair_does_not_pivot_through_catalan(translator, src, tgt):
    route = translator.route(src, tgt)
    assert "ca" not in route.pivots
    assert not [m for m in route.model_ids if m.startswith("aina-translator")]


@pytest.mark.parametrize("src,tgt,model", [
    ("ca", "en", "aina-translator-ca-en-int8"),
    ("en", "ca", "aina-translator-en-ca-int8"),
])
def test_catalan_endpoint_keeps_the_aina_model(translator, src, tgt, model):
    assert translator.route(src, tgt).model_ids == (model,)


def cap(model_id, pair):
    return Capability(model_id=model_id, arch="marian", license="Apache-2.0",
                      license_tier="permissive", size_mb=100, pair=pair)


def test_catalan_stays_the_pivot_when_it_is_the_only_route():
    graph = TranslationGraph([cap("a-ca", ("a", "ca")), cap("ca-b", ("ca", "b"))],
                             pivot_preference=("ca",))
    assert graph.route("a", "b").pivots == ("ca",)


def test_catalan_pivot_is_dropped_for_a_route_one_hop_longer():
    graph = TranslationGraph([
        cap("a-ca", ("a", "ca")), cap("ca-b", ("ca", "b")),
        cap("a-x", ("a", "x")), cap("x-y", ("x", "y")), cap("y-b", ("y", "b")),
    ], pivot_preference=("ca", "x", "y"), max_hops=3)
    assert graph.route("a", "b").pivots == ("x", "y")
