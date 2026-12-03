"""Routes do not depend on which extras a host installed, unless asked to."""

import logging

import pytest

from linguonnx.translate import distance, load_translator

FALLBACK_WARNING = "pivot_ranking='auto' fell back"


@pytest.mark.parametrize("installed", [True, False])
def test_the_default_ranking_is_the_table_on_every_host(monkeypatch, installed):
    monkeypatch.setattr(distance, "available", lambda: installed)
    assert load_translator().pivot_ranking == "table"


def test_a_two_hop_route_reports_the_table_as_its_basis():
    route = load_translator().route("pt", "eu")
    assert route.n_hops == 2
    assert route.pivot_basis == "table"


def test_a_plain_load_does_not_warn_about_the_extra(monkeypatch, caplog):
    monkeypatch.setattr(distance, "available", lambda: False)
    with caplog.at_level(logging.WARNING):
        load_translator()
    assert FALLBACK_WARNING not in caplog.text


def test_asking_for_auto_still_warns_when_it_degrades(monkeypatch, caplog):
    monkeypatch.setattr(distance, "available", lambda: False)
    with caplog.at_level(logging.WARNING):
        translator = load_translator(pivot_ranking="auto")
    assert translator.pivot_ranking == "table"
    assert FALLBACK_WARNING in caplog.text


def test_asking_for_auto_still_ranks_phonologically_when_it_can(monkeypatch):
    monkeypatch.setattr(distance, "available", lambda: True)
    assert load_translator(pivot_ranking="auto").pivot_ranking == "phonological"
