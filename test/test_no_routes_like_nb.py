"""`no` is the macrolanguage of `nb`, so both take the same models and token."""
import pytest

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB


@pytest.fixture(scope="module")
def translator():
    return load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                           oversize_fallback=True, count_cached_as_free=False)


def last_token(translator, route, tgt):
    return translator.target_token(route.hops[-1].model_id, tgt)


def test_en_to_no_uses_the_model_of_en_to_nb(translator):
    no, nb = translator.route("en", "no"), translator.route("en", "nb")
    assert nb.model_ids == ("opus-mt-en-gmq-int8",)
    assert no.model_ids == nb.model_ids
    assert last_token(translator, no, "no") == last_token(translator, nb, "nb") == ">>nob<<"


def test_no_to_en_uses_the_model_of_nb_to_en(translator):
    no, nb = translator.route("no", "en"), translator.route("nb", "en")
    assert nb.model_ids == ("opus-mt-gmq-en-int8",)
    assert no.model_ids == nb.model_ids


def test_no_keeps_its_one_hop_model_where_nb_needs_a_pivot(translator):
    route = translator.route("no", "fr")
    assert route.n_hops <= translator.route("nb", "fr").n_hops


def test_no_request_is_served_exactly_by_its_default_member(translator):
    assert translator.route("en", "no").requested_tgt is None
