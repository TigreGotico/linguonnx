"""`NoRouteError` names a related language for a tag that no model names.

The rows are in `RELATED_LANGUAGES`: Marwari (`mwr`) names Rajasthani (`raj`).
`rwr` and `dhd` are members of the macrolanguage `mwr`.
"""

import pytest

import linguonnx.translate as translate
from linguonnx import load_translator
from linguonnx.translate import NoRouteError


def entry(tgt, tier="permissive"):
    return {"model_id": f"en-{tgt}", "arch": "marian", "license": "MIT",
            "license_tier": tier, "size_mb": 100, "precision": "int8",
            "pair": ["en", tgt]}


def message(monkeypatch, targets, src, tgt, **excluded):
    registry = {e["model_id"]: e for e in [entry(t) for t in targets]
                + [entry(t, tier) for t, tier in excluded.items()]}
    monkeypatch.setattr(translate, "list_models", lambda kind="lid": registry)
    translator = load_translator(pivot_ranking="table", max_model_mb=None,
                                 count_cached_as_free=False)
    with pytest.raises(NoRouteError) as caught:
        translator.route(src, tgt)
    return str(caught.value)


@pytest.mark.parametrize("tgt", ["mwr", "rwr", "dhd", "mwr-IN"])
def test_a_marwari_tag_names_the_rajasthani_model(monkeypatch, tgt):
    assert message(monkeypatch, ["raj", "fr"], "en", tgt) == (
        f"no route from 'en' to {tgt!r} within 2 hop(s) -- no model names "
        f"{tgt!r}; the same language group has 'raj'")


def test_both_ends_get_their_sentence(monkeypatch):
    assert message(monkeypatch, ["raj", "fr"], "rwr", "dhd").endswith(
        "-- no model names 'rwr'; the same language group has 'raj'"
        " -- no model names 'dhd'; the same language group has 'raj'")


def test_no_hint_when_no_model_names_the_related_language(monkeypatch):
    assert message(monkeypatch, ["fr"], "en", "mwr") == (
        "no route from 'en' to 'mwr' within 2 hop(s)")


@pytest.mark.parametrize("tgt", [
    "mup",   # Malvi: in the Rajasthani clade of linguatag, not in `mwr`
    "rom",   # Romani and Awadhi share a clade that is a whole branch
    "aal", "brh", "za", "rsk",   # each shares a family-level clade with a model
    "zzz", "x-foo"])
def test_a_language_with_no_row_gets_no_hint(monkeypatch, tgt):
    assert message(monkeypatch, ["raj", "awa", "taq", "tcy", "shn", "bs"],
                   "en", tgt) == f"no route from 'en' to {tgt!r} within 2 hop(s)"


@pytest.mark.parametrize("tgt", ["aal", "brh", "za", "rsk", "hop", "bgc"])
def test_the_real_registry_gives_no_hint_for_a_distant_relative(tgt):
    with pytest.raises(NoRouteError) as caught:
        load_translator(pivot_ranking="table").route("en", tgt)
    assert str(caught.value) == f"no route from 'en' to {tgt!r} within 2 hop(s)"


def test_a_tag_that_a_model_names_gets_no_hint(monkeypatch):
    # No model goes from raj to mwr's group, but `fr` and `raj` are both named.
    assert message(monkeypatch, ["raj", "fr"], "fr", "raj") == (
        "no route from 'fr' to 'raj' within 2 hop(s)")


def test_a_tag_that_a_filtered_out_model_names_keeps_the_hint_of_the_filter(monkeypatch):
    text = message(monkeypatch, ["raj"], "en", "mwr", mwr="non-commercial")
    assert "no model names" not in text
    assert text.endswith("pass include_noncommercial=True to use them")
    assert "no model names" not in message(monkeypatch, ["raj", "fr"], "fr", "mwr",
                                           mwr="non-commercial")
