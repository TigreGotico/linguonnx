"""A fine-tune takes the licence of its base model, not only its own card's.

NLLB-200 is CC-BY-NC-4.0, so a fine-tune of it is non-commercial even when
its Hub card states Apache-2.0 (linguonnx#262).
"""
import importlib.util
from pathlib import Path

import pytest

from linguonnx import model_manager
from linguonnx.translate import _select_entries

SYNC_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "sync_registry.py"
_spec = importlib.util.spec_from_file_location("sync_registry", SYNC_SCRIPT)
sync_registry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync_registry)

TRANSLATE = model_manager.list_models(kind="translate")
FINE_TUNES = sorted(
    model_id for model_id in TRANSLATE
    if sync_registry.FINE_TUNE_BASES.get(model_id.removesuffix("-int8"))
    in sync_registry.NON_COMMERCIAL_BASES)


def test_every_listed_fine_tune_is_registered():
    assert len(FINE_TUNES) == 2 * len(sync_registry.FINE_TUNE_BASES) == 14


@pytest.mark.parametrize("model_id", FINE_TUNES)
def test_a_fine_tune_of_a_non_commercial_base_is_non_commercial(model_id):
    entry = TRANSLATE[model_id]
    assert entry["license_tier"] == "non-commercial"
    assert entry["license_note"] == "fine-tune of NLLB-200 (CC-BY-NC-4.0)"
    assert entry["license"] == "Apache-2.0"


def test_the_default_selection_leaves_them_out():
    default = set(_select_entries(None, False, None))
    opted_in = set(_select_entries(None, True, None))
    assert not default & set(FINE_TUNES)
    assert set(FINE_TUNES) <= opted_in


def test_every_nllb_export_is_non_commercial():
    """An NLLB fine-tune that is missing from FINE_TUNE_BASES fails here."""
    permissive = sorted(m for m, e in TRANSLATE.items()
                        if e["arch"] == "nllb" and e["license_tier"] != "non-commercial")
    assert not permissive
