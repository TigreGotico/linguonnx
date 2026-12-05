"""The `pivot_ranking` fallback without orthography2ipa: quiet for the
default, an error for an explicit request."""
import logging
import sys

import pytest

from linguonnx.translate import load_translator


@pytest.fixture
def without_distance(monkeypatch):
    monkeypatch.setitem(sys.modules, "orthography2ipa", None)


def test_default_load_logs_no_warning(without_distance, caplog):
    with caplog.at_level(logging.DEBUG, logger="linguonnx"):
        translator = load_translator()
    assert translator.graph.pivot_ranking == "table"
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert any(r.levelno == logging.DEBUG
               and r.getMessage().startswith("pivot_ranking='auto' fell back to 'table'")
               for r in caplog.records)


def test_explicit_phonological_request_raises(without_distance):
    with pytest.raises(ValueError, match=r"^pivot_ranking='phonological' needs orthography2ipa"):
        load_translator(pivot_ranking="phonological")
