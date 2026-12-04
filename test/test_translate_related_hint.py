"""`NoRouteError` names the languages of the same group when no model names a tag.

The groups are the clades of linguatag: `mwr` and `raj` are the two children of
the Rajasthani clade, and `rwr` and `dhd` are members of `mwr`.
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
    assert message(monkeypatch, ["raj", "awa"], "rwr", "rom").endswith(
        "-- no model names 'rwr'; the same language group has 'raj'"
        " -- no model names 'rom'; the same language group has 'awa'")


def test_a_group_of_three_is_named_in_tag_order(monkeypatch):
    assert message(monkeypatch, ["mag", "awa", "dv"], "en", "rom").endswith(
        "-- no model names 'rom'; the same language group has 'awa', 'dv', 'mag'")


def test_a_larger_group_gives_no_hint(monkeypatch):
    assert message(monkeypatch, ["mag", "awa", "dv", "hif"], "en", "rom") == (
        "no route from 'en' to 'rom' within 2 hop(s)")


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
