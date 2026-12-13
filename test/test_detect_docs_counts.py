"""Numbers on docs/detect.md that come from a model's own label list and config.

The label list and config of each model are small files on the Hugging Face
repo, pinned by the registry revision, so these tests download only those.
"""

import json
import re
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download

from linguonnx.detect.hashing import BOW, EOW, compute_subwords
from linguonnx.detect.labels import LabelMapper, collapse_variety
from linguonnx.model_manager import registry_entry

pytestmark = pytest.mark.network

DOC = " ".join((Path(__file__).resolve().parent.parent / "docs" / "detect.md")
               .read_text(encoding="utf-8").split())


def side_file(model_id, name):
    entry = registry_entry(model_id)
    path = hf_hub_download(entry["hf_repo"], name, revision=entry["revision"])
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def glot_labels():
    return side_file("glotlid-int8", "labels.json")


def test_glotlid_label_and_tag_counts(glot_labels):
    mapper = LabelMapper(glot_labels)
    assert len(glot_labels) == registry_entry("glotlid-int8")["num_labels"]
    assert f"GlotLID's {len(glot_labels)} labels yield {len(mapper.available_languages)} distinct tags" in DOC
    assert f"print(len(det.available_languages))               # {len(mapper.available_languages)} " in (
        (Path(__file__).resolve().parent.parent / "docs" / "detect.md").read_text(encoding="utf-8"))


def test_glotlid_variety_counts(glot_labels):
    mapper = LabelMapper(glot_labels)

    def varieties(macro):
        return [label for label in glot_labels
                if collapse_variety(mapper.to_bcp47(label)).split("-")[0] == macro]

    assert f"There are {len(varieties('ar'))} Arabic and {len(varieties('zh'))} Chinese varieties" in DOC, (
        len(varieties("ar")), len(varieties("zh")))


def test_afrolid_has_518_labels_of_which_517_are_languages():
    id2label = side_file("afrolid_1.5-int8", "config.json")["id2label"]
    assert len(id2label) == registry_entry("afrolid_1.5-int8")["num_labels"]
    assert "nan_lang" in id2label.values()
    assert f"{len(id2label) - 1} African languages and varieties" in DOC
    assert f"one of its {len(id2label) - 1} languages" in DOC


def test_lid176_has_16_dimensions():
    assert side_file("lid176-int8", "config.json")["dim"] == 16
    assert "with 16 dimensions" in DOC


def test_a_200000_character_word_costs_800000_features_and_820_mb():
    config = side_file("glotlid-int8", "config.json")
    ids = compute_subwords(BOW + "a" * 200_000 + EOW, config["minn"], config["maxn"],
                           config["bucket"], config["nwords"])
    gather_mb = len(ids) * config["dim"] * 4 / 1e6
    assert round(len(ids), -4) == 800_000
    assert round(gather_mb, -1) == 820
    assert f"about {800_000:,} feature ids with GlotLID. At" in DOC
    assert f"{config['dim']} floats each, the embedding gather is about 820 MB" in DOC
