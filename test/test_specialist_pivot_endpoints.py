"""A specialist outranks other pivots only when its language is an endpoint."""
import pytest

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB
from linguonnx.translate.graph import Capability, TranslationGraph


@pytest.fixture(scope="module")
def translator():
    return load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                           oversize_fallback=True, count_cached_as_free=False)


def test_mirandese_to_english_skips_catalan_and_takes_the_smallest(translator):
    route = translator.route("mwl", "en")
    assert "ca" not in route.pivots
    smallest = min(r.total_size_mb for r in translator.graph.routes("mwl", "en"))
    assert route.total_size_mb == smallest == 328


def test_german_to_portuguese_dedicated_skips_catalan(translator):
    route = translator.route("de", "pt", prefer="dedicated")
    assert "ca" not in route.pivots
    assert route.n_hops == 1 or route.pivots == ("en",)


def marian(model_id, pair, size_mb, release_date=None):
    return Capability(model_id=model_id, arch="marian", license="Apache-2.0",
                      license_tier="permissive", size_mb=size_mb, pair=pair,
                      release_date=release_date)


def test_smaller_route_beats_a_newer_larger_one_of_the_same_tier():
    graph = TranslationGraph([
        marian("new-a-b", ("a", "b"), 900, "2024-02-09"),
        marian("new-b-d", ("b", "d"), 900, "2024-02-09"),
        marian("old-a-c", ("a", "c"), 300),
        marian("old-c-d", ("c", "d"), 300),
    ], pivot_preference=("b", "c"))
    assert graph.route("a", "d").pivots == ("c",)
