"""Every MADLAD target tag sends a piece of MADLAD's own vocabulary.

The registry speaks BCP-47 and MADLAD spells its pieces its own way: `fr-CA`
is `<2fr_CA>`, `sr-Latn` is `<2sh>`, `fa-AF` is `<2prs>`. A tag sent as
`<2fr-CA>` is not a piece, and `T5SpmTokenizer` refuses it, so every such
language raised at translation time while routing offered it.
"""
import sys
import urllib.request
from pathlib import Path

import pytest

from linguonnx.detect.labels import to_bcp47
from linguonnx.model_manager import list_models
from linguonnx.translate.models import load_model
from linguonnx.translate.tokenizers import T5SpmTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from registry import labels  # noqa: E402

TRANSLATE = list_models(kind="translate")
MADLAD = sorted(k for k, e in TRANSLATE.items() if e["arch"] == "madlad")


def _targets(model_id):
    entry = TRANSLATE[model_id]
    return entry.get("languages") or entry.get("tgt_languages")


#: The MADLAD entries that write `kmz-Latn`. The regional fine-tunes read it only
#: as a source, and MADLAD sends no source piece.
KMZ_WRITERS = [model_id for model_id in MADLAD if "kmz-Latn" in _targets(model_id)]


@pytest.mark.parametrize("model_id", MADLAD)
def test_no_target_piece_is_spelled_as_a_bcp47_tag(model_id):
    model = load_model(model_id)
    assert not [tag for tag in _targets(model_id) if "-" in model.native_code(tag)]


@pytest.mark.parametrize("model_id", ["madlad400-3b-mt", "madlad400-3b-mt-int8"])
def test_every_base_target_tag_maps_back_from_its_piece(model_id):
    """The fine-tunes map `oc` to `oc_aranes` on purpose; the base model's
    pieces are its own languages, each spelled the MADLAD way."""
    model = load_model(model_id)
    for tag in _targets(model_id):
        native = model.native_code(tag)
        assert native == tag or to_bcp47(native) == tag, (tag, native)


@pytest.mark.parametrize("tag,piece", [("fr-CA", "fr_CA"), ("sr-Latn", "sh"),
                                       ("fa-AF", "prs"), ("zh-Hant", "zh_Hant"),
                                       ("kmz-Latn", "kmz_Latn"), ("crh", "crh"),
                                       ("pt", "pt")])
def test_the_base_model_sends_its_own_spelling(tag, piece):
    assert load_model("madlad400-3b-mt-int8").native_code(tag) == piece


def test_both_base_quantizations_write_kmz():
    assert {"madlad400-3b-mt", "madlad400-3b-mt-int8"} <= set(KMZ_WRITERS)


@pytest.mark.parametrize("model_id", KMZ_WRITERS)
def test_every_kmz_writer_sends_the_latin_piece(model_id):
    assert load_model(model_id).native_code("kmz-Latn") == "kmz_Latn"


def test_the_tag_mapping_keeps_the_piece_spelled_as_the_tag():
    """`crh` and `crh_Latn` both normalise to `crh`; `<2crh>` is the piece
    sent. A renamed code records its piece, a family code is dropped."""
    tags, native = labels._madlad_tags(
        ["crh_Latn", "crh", "fr_CA", "sh", "prs", "kmz_Latn", "pt", "ber"])
    assert tags == ["crh", "fa-AF", "fr-CA", "kmz-Latn", "pt", "sr-Latn"]
    assert native == {"fa-AF": "prs", "fr-CA": "fr_CA", "kmz-Latn": "kmz_Latn",
                      "sr-Latn": "sh"}


@pytest.mark.network
def test_every_base_target_piece_is_in_the_vocabulary(tmp_path):
    url = "https://huggingface.co/OpenVoiceOS-Model-Exports/madlad400-3b-mt-onnx/resolve/main/spiece.model"
    path = tmp_path / "spiece.model"
    with urllib.request.urlopen(url, timeout=120) as response:
        path.write_bytes(response.read())
    tokenizer = T5SpmTokenizer(path)
    model = load_model("madlad400-3b-mt-int8")
    refused = []
    for tag in _targets("madlad400-3b-mt-int8"):
        try:
            tokenizer.encode("Good day.", prefix=f"<2{model.native_code(tag)}>")
        except ValueError:
            refused.append(tag)
    assert refused == []
