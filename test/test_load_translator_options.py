"""Each keyword of ``load_translator`` reaches the Translator it builds.

Every option is set to a value that differs from its default. The option table
in ``docs/translate.md`` lists the same keywords.
"""
import inspect
import re
from pathlib import Path

import pytest

from linguonnx import model_manager
from linguonnx.translate import (GenerationConfig, is_quality_flagged,
                                 load_translator)
from linguonnx.model_manager import list_models

ROOT = Path(__file__).resolve().parent.parent
OPUS = "opus-mt-pt-en-int8"


def _registry():
    return list_models(kind="translate")


CHECKS = {
    "models": ([OPUS], lambda tx: set(tx.models) == {OPUS}),
    "model": (OPUS, lambda tx: set(tx.models) == {OPUS}),
    "prefer": ("dedicated", lambda tx: tx.prefer == "dedicated"),
    "max_hops": (3, lambda tx: tx.max_hops == 3),
    "precision": ("fp32", lambda tx: {e.get("precision") for e in tx.models.values()}
                  <= {"fp32", None}),
    "include_noncommercial": (True, lambda tx: any(
        e["license_tier"] == "non-commercial" for e in tx.models.values())),
    "exclude_flagged": (True, lambda tx: not any(
        is_quality_flagged(m, _registry()) for m in tx.models)),
    "min_chrf": (50.0, lambda tx: all(
        (e.get("quality") or {}).get("chrf_vs_ref") is None
        or e["quality"]["chrf_vs_ref"] >= 50.0 for e in tx.models.values())),
    "pivot_preference": (["fr"], lambda tx: tx.graph.pivot_preference == ("fr",)),
    "pivot_ranking": ("table", lambda tx: tx.pivot_ranking == "table"),
    "max_model_mb": (321, lambda tx: tx.max_model_mb == 321),
    "count_cached_as_free": (False, lambda tx: tx.count_cached_as_free is False),
    "oversize_fallback": (True, lambda tx: tx.oversize_fallback is True),
    "generation": (GenerationConfig(num_beams=2, max_new_tokens=64),
                   lambda tx: (tx.generation.num_beams,
                               tx.generation.max_new_tokens) == (2, 64)),
    "model_cache_size": (2, lambda tx: tx._cache_size == 2),
    "max_loaded_mb": (900, lambda tx: tx._max_loaded_mb == 900),
    "max_concurrent_translations": (2, lambda tx: tx._max_concurrent == 2),
    "fetch_on_demand": (False, lambda tx: tx.fetch_on_demand is False),
    "providers": (["CPUExecutionProvider"],
                  lambda tx: tx._providers == ["CPUExecutionProvider"]),
    "threads": (2, lambda tx: tx._threads == 2),
}


def _keywords():
    return {name for name, p in inspect.signature(load_translator).parameters.items()
            if p.kind is not p.VAR_KEYWORD}


def test_every_keyword_has_a_check():
    assert set(CHECKS) == _keywords()


def test_every_keyword_has_a_docs_row():
    text = (ROOT / "docs" / "translate.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| `(\w+)` \|", text, flags=re.MULTILINE))
    assert _keywords() <= rows


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_keyword_reaches_the_translator(name, monkeypatch):
    value, check = CHECKS[name]
    if name == "fetch_on_demand":
        monkeypatch.setattr(model_manager, "is_cached", lambda *a, **k: True)
    assert check(load_translator(**{name: value}))


def test_generation_reaches_the_decoder(monkeypatch):
    seen = []

    class Spy:
        def translate(self, text, src, tgt, config=None, target_token=None):
            seen.append(config)
            return text

    tx = load_translator(model=OPUS, generation=GenerationConfig(num_beams=1))
    monkeypatch.setattr(tx, "model", lambda model_id: Spy())
    tx.translate("bom dia", src="pt", tgt="en")
    assert [c.num_beams for c in seen] == [1]


@pytest.mark.parametrize("name,value", [("num_beams", 1), ("max_new_tokens", 64),
                                        ("length_penalty", 0.5),
                                        ("no_repeat_ngram_size", 3)])
def test_deprecated_decode_keyword_maps_to_generation(name, value):
    with pytest.warns(DeprecationWarning, match="GenerationConfig"):
        tx = load_translator(**{name: value})
    assert getattr(tx.generation, name) == value


def test_deprecated_max_routes_still_reaches_the_graph():
    with pytest.warns(DeprecationWarning, match="max_routes"):
        tx = load_translator(max_routes=3)
    assert tx.graph.max_routes == 3


def test_decode_keyword_and_generation_together_is_an_error():
    with pytest.raises(TypeError, match="generation"):
        load_translator(num_beams=1, generation=GenerationConfig())


def test_unknown_keyword_is_an_error():
    with pytest.raises(TypeError, match="beam_size"):
        load_translator(beam_size=2)
