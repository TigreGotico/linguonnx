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


def test_no_request_is_served_by_the_nb_node(translator):
    route = translator.route("en", "no")
    assert route.tgt == "nb"
    assert route.requested_tgt is None


@pytest.mark.parametrize("tgt,token", [
    ("no-NO", ">>nob<<"), ("nb-NO", ">>nob<<"), ("nn-NO", ">>nno<<"),
])
def test_norwegian_region_tag_gets_the_gmq_token(translator, tgt, token):
    route = translator.route("en", tgt)
    assert route.model_ids == ("opus-mt-en-gmq-int8",)
    assert translator.target_token(route.model_ids[-1], tgt) == token


@pytest.mark.parametrize("tgt,model,token", [
    ("es-CO", "opus-mt-en-es-int8", None),
    ("pt-BR", "opus-mt-en-pt-int8", ">>pob<<"),
    ("pt-PT", "opus-mt-en-pt-int8", ">>por<<"),
    ("zh-TW", "madlad400-3b-mt-int8", None),
])
def test_other_region_tokens_are_unchanged(translator, tgt, model, token):
    assert translator.target_token(model, tgt) == token
