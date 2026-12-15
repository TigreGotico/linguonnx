"""The precision and speed numbers of docs/translate.md and docs/speed.md,
recomputed from benchmarks/speed.json and the registry. No network, except
the one test marked `network`."""

import json
import statistics
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEED = json.loads((ROOT / "benchmarks" / "speed.json").read_text(encoding="utf-8"))
REGISTRY = json.loads(
    (ROOT / "linguonnx" / "model_index" / "translate.json").read_text(encoding="utf-8"))
TRANSLATE_DOC = " ".join((ROOT / "docs" / "translate.md").read_text(encoding="utf-8").split())
SPEED_DOC = " ".join((ROOT / "docs" / "speed.md").read_text(encoding="utf-8").split())

TARGETS = ["pt-PT", "pt-BR", "es", "fr", "de"]
SAME_MODEL_TARGETS = ["es", "fr", "de"]
MS = {(r["package"], r["tgt"], r["precision"], r["num_beams"]): r["median_ms"]
      for r in SPEED["rows"]}


def ms(tgt, precision, beams):
    return MS[("linguonnx", tgt, precision, beams)]


def argos(tgt):
    return MS[("argos-translate", tgt, "default", 4)]


def span(ratios):
    return f"{min(ratios):.1f} to {max(ratios):.1f}"


def test_fp32_is_faster_for_every_pair_and_beam_count():
    for tgt in TARGETS:
        for beams in (1, 4):
            assert ms(tgt, "fp32", beams) < ms(tgt, "int8", beams), (tgt, beams)


def test_speed_page_ratios():
    assert f"{span([ms(t, 'int8', 4) / argos(t) for t in TARGETS])} times the" in SPEED_DOC
    assert f"takes {span([ms(t, 'fp32', 1) / argos(t) for t in TARGETS])} times as long" in SPEED_DOC
    assert f"by {span([ms(t, 'int8', 4) / ms(t, 'int8', 1) for t in TARGETS])} for int8" in SPEED_DOC
    assert f"by {span([ms(t, 'fp32', 4) / ms(t, 'fp32', 1) for t in TARGETS])} for fp32" in SPEED_DOC
    assert f"Those rows take {span([ms(t, 'fp32', 4) / argos(t) for t in TARGETS])} times" in SPEED_DOC
    one = span([ms(t, "int8", 1) / ms(t, "fp32", 1) for t in SAME_MODEL_TARGETS])
    four = span([ms(t, "int8", 4) / ms(t, "fp32", 4) for t in SAME_MODEL_TARGETS])
    assert f"int8 takes {one} times as long as fp32 with 1 beam and {four}" in SPEED_DOC


def test_same_model_pairs_use_one_model_for_both_precisions():
    for tgt in SAME_MODEL_TARGETS:
        models = {r["precision"]: r["models"] for r in SPEED["rows"]
                  if r["package"] == "linguonnx" and r["tgt"] == tgt}
        assert [m.removesuffix("-int8") for m in models["int8"]] == models["fp32"]


def test_pt_has_the_slowest_int8_rows_with_one_beam():
    slowest = sorted(TARGETS, key=lambda t: ms(t, "int8", 1))[-2:]
    assert sorted(slowest) == ["pt-BR", "pt-PT"]
    assert "`opus-mt-en-pt-int8`, which has 441 MB" in SPEED_DOC


def test_model_sizes_in_speed_page():
    assert f"{REGISTRY['opus-mt-en-pt-int8']['size_mb']} MB in the registry" in SPEED_DOC
    assert f"which has {REGISTRY['opus-mt-en-es-int8']['size_mb']} MB" in SPEED_DOC


def twin_sizes():
    return [(REGISTRY[k[:-5]]["size_mb"], v["size_mb"]) for k, v in REGISTRY.items()
            if v.get("precision") == "int8" and k[:-5] in REGISTRY
            and REGISTRY[k[:-5]]["precision"] == "fp32"]


def test_int8_size_ratio_in_translate_page():
    pairs = twin_sizes()
    ratios = [fp32 / int8 for fp32, int8 in pairs]
    n_int8 = sum(1 for v in REGISTRY.values() if v.get("precision") == "int8")
    assert len(pairs) == n_int8  # every int8 entry has an fp32 twin
    text = TRANSLATE_DOC
    assert (f"For the {len(pairs)} models that ship in both precisions, the int8 files "
            f"are {min(ratios):.1f} to {max(ratios):.1f} times smaller than the fp32 files, "
            f"and the median is {statistics.median(ratios):.1f} times.") in text
    fp32 = REGISTRY["opus-mt-en-es"]["size_mb"]
    int8 = REGISTRY["opus-mt-en-es-int8"]["size_mb"]
    assert f"is {fp32} MB in fp32 and {int8} MB in int8" in text


def test_translate_page_names_the_measured_speed_order():
    assert "int8 is not faster" in TRANSLATE_DOC
    assert "(speed.md)" in TRANSLATE_DOC


def test_default_precision_is_int8():
    from linguonnx.translate import load_translator
    import inspect
    assert inspect.signature(load_translator).parameters["precision"].default == "int8"


@pytest.mark.network
def test_published_config_sizes():
    base = "https://huggingface.co/OpenVoiceOS-Model-Exports/%s/raw/main/int8/config.json"
    got = {}
    for repo in ("opus-mt-en-pt-onnx", "opus-mt-en-es-onnx"):
        with urllib.request.urlopen(base % repo, timeout=30) as f:
            cfg = json.load(f)
        got[repo] = (cfg["d_model"], cfg["encoder_ffn_dim"])
    assert got == {"opus-mt-en-pt-onnx": (1024, 4096), "opus-mt-en-es-onnx": (512, 2048)}
    assert "`d_model` 1024 and `encoder_ffn_dim` 4096" in SPEED_DOC
    assert "sets 512 and 2048" in SPEED_DOC
