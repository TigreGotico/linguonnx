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


def test_remainder_with_four_beams_in_speed_page():
    both = span([ms(t, "fp32", 4) / argos(t) for t in TARGETS])
    assert f"fp32 still takes {both} times as long as argos-translate" in SPEED_DOC


def test_config_sizes_in_speed_page():
    assert "`d_model` 1024 and `encoder_ffn_dim` 4096" in SPEED_DOC
    assert "sets 512 and 2048" in SPEED_DOC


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


ROUTER_ORDER = ("flagged hops, hop count, unproven hops, multilingual hops, "
                "non-specialist hops, licence tier and total size")


def test_router_order_sentence_matches_route_key():
    from types import SimpleNamespace
    from linguonnx.translate.graph import _route_key
    hop = SimpleNamespace(specialist=False, provenance_org=None, release_date=None,
                          license_tier="permissive")
    route = SimpleNamespace(n_flagged_hops=101, n_hops=102, n_multilingual_hops=104,
                            n_non_specialist_hops=105, total_size_mb=107, pivot_rank=108,
                            hops=[hop, hop], model_ids=("m",))
    key = _route_key(route, "fewest_hops")
    at = {name: key.index(v) for name, v in
          [("flagged", 101), ("hops", 102), ("multi", 104), ("nonspec", 105), ("size", 107)]}
    # unproven sits between hops and multi, the licence tier between nonspec and size
    assert (at["flagged"], at["hops"], at["multi"], at["nonspec"], at["size"]) == (0, 1, 3, 4, 6)
    assert len(ROUTER_ORDER.replace(" and ", ", ").split(", ")) == 7
    assert f"the router ranks the routes by {ROUTER_ORDER}, in that order" in TRANSLATE_DOC
    assert "decides only between routes that tie on the six earlier terms" in TRANSLATE_DOC


def route_ids(precision, tgt, missing_extra=False):
    from unittest import mock
    from linguonnx.translate import load_translator
    import linguonnx.translate._capability as cap
    absent = (lambda extra: ["sacremoses"] if extra == "opennmt" else []) \
        if missing_extra else (lambda extra: [])
    cap._registry_runnability.cache_clear()
    try:
        with mock.patch.object(cap, "missing_extra_packages", absent):
            return load_translator(precision=precision).route("en", tgt).model_ids
    finally:
        cap._registry_runnability.cache_clear()


def test_fp32_route_advice_in_translate_page():
    assert route_ids("fp32", "pt-BR") == ("nos-coda_iacobus-en-pt",)
    assert route_ids("fp32", "pt-BR", missing_extra=True) == ("opus-mt-en-pt",)
    assert route_ids("fp32", "sw") == ("m2m100-418M",)
    assert route_ids("int8", "sw") == ("m2m100-418M-int8",)
    assert REGISTRY["nos-coda_iacobus-en-pt"]["extra"] == "opennmt"
    size = lambda m: REGISTRY[m]["size_mb"]
    assert (f"`nos-coda_iacobus-en-pt` ({size('nos-coda_iacobus-en-pt')} MB, needs the "
            f"`opennmt` extra), or `opus-mt-en-pt` ({size('opus-mt-en-pt')} MB) without "
            "that extra") in TRANSLATE_DOC
    assert (f"en→sw uses `m2m100-418M` ({size('m2m100-418M')} MB) in fp32 and "
            f"`m2m100-418M-int8` ({size('m2m100-418M-int8')} MB) in int8") in TRANSLATE_DOC
    assert size("m2m100-418M") > 4000
    assert "use less disk space" in TRANSLATE_DOC


@pytest.mark.network
def test_published_config_sizes():
    base = "https://huggingface.co/OpenVoiceOS-Model-Exports/%s/raw/main/int8/config.json"
    got = {}
    for repo in ("opus-mt-en-pt-onnx", "opus-mt-en-es-onnx"):
        with urllib.request.urlopen(base % repo, timeout=30) as f:
            cfg = json.load(f)
        got[repo] = (cfg["d_model"], cfg["encoder_ffn_dim"])
    assert got == {"opus-mt-en-pt-onnx": (1024, 4096), "opus-mt-en-es-onnx": (512, 2048)}


PROFILE = json.loads((ROOT / "benchmarks" / "decode_profile.json").read_text(encoding="utf-8"))
PROFILE_ROWS = {r["num_beams"]: r for r in PROFILE["settings"]}


def test_profile_parts_add_up_to_the_wall_time():
    for beams, row in PROFILE_ROWS.items():
        parts = (row["onnxruntime_run_ms"] + row["step_feeds_and_cache_dict_ms"]
                 + row["beam_reorder_ms"] + row["log_softmax_ms"] + row["other_python_ms"])
        assert parts == pytest.approx(row["wall_ms"], abs=0.05), beams
        assert row["floor_ms"] <= row["onnxruntime_run_ms"], beams
        assert row["wall_ms"] == pytest.approx(
            statistics.median(row["wall_ms_of_each_repeat"]), abs=0.06), beams
        assert len(row["wall_ms_of_each_repeat"]) == PROFILE["repeats"]


def test_profile_cache_inputs_match_the_graph_facts():
    assert PROFILE["model"] == "opus-mt-en-da"
    assert PROFILE["graphs_in_registry"] == [
        "decoder_model.onnx", "decoder_with_past_model.onnx", "encoder_model.onnx"]
    # 6 layers, each with self-attention and cross-attention, key and value;
    # the with-past graph returns only the self-attention half
    assert PROFILE["cache_inputs_of_decoder_with_past"] == 24
    assert PROFILE["cache_inputs_the_graph_returns"] == 12


def test_profile_numbers_in_speed_page():
    one, four = PROFILE_ROWS[1], PROFILE_ROWS[4]
    share = lambda row, key: f"{row['share_percent'][key]:.1f} %"  # noqa: E731
    assert f"| Time per sentence | {one['wall_ms']:.1f} ms | {four['wall_ms']:.1f} ms |" in SPEED_DOC
    for label, key in [("Graph runs of ONNX Runtime", "onnxruntime_run"),
                       ("Feeds and cache dict of each step", "step_feeds_and_cache_dict"),
                       ("Beam reorder", "beam_reorder"), ("Log-softmax", "log_softmax"),
                       ("Other Python (tokenizer, loop, beam bookkeeping)", "other_python"),
                       ("Graph time alone (median run time times the run count)", "floor")]:
        assert f"| {label} | {share(one, key)} | {share(four, key)} |" in SPEED_DOC, label
    assert (f"A sentence takes {one['decoder_steps_per_sentence']:.1f} decoder steps with 1 beam "
            f"and {four['decoder_steps_per_sentence']:.1f} with 4 beams") in SPEED_DOC
    assert (f"takes {one['median_past_run_ms']:.1f} ms with 1 beam and "
            f"{four['median_past_run_ms']:.1f} ms with 4 beams") in SPEED_DOC
    python = 100 - four["share_percent"]["onnxruntime_run"]
    assert f"at most {python:.1f} % of the time" in SPEED_DOC
    assert f"the graph runs are {four['share_percent']['onnxruntime_run']} % or more" in SPEED_DOC
    assert "These shares are for `opus-mt-en-da` only." in SPEED_DOC
