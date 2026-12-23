"""The measured numbers in the docs equal benchmarks/results.json, which scripts/benchmark.py writes."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks/results.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT / "docs" / "img"))
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark  # noqa: E402
import plot_budgets  # noqa: E402


@pytest.fixture(autouse=True)
def library_default_limits(monkeypatch):
    """The docs describe the library defaults, not the operator's size budget."""
    monkeypatch.delenv("LINGUONNX_MAX_MODEL_MB", raising=False)
    monkeypatch.delenv("LINGUONNX_MAX_DOWNLOAD_MB", raising=False)
    # Both modules froze LINGUONNX_MAX_MODEL_MB when linguonnx was first imported.
    monkeypatch.setattr("linguonnx.limits.MAX_MODEL_MB", None)
    monkeypatch.setattr("linguonnx.translate.graph.MAX_MODEL_MB", None)


def page(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def table_rows(text, first_cell):
    return [[c.strip() for c in line.strip("|").split("|")]
            for line in text.splitlines() if re.match(rf"\| {first_cell} \|", line)]


def test_budget_figure_data():
    committed = json.loads((ROOT / "docs/img/budgets.json").read_text(encoding="utf-8"))
    assert plot_budgets.budgets() == committed


def test_budget_alt_text_table_and_prose():
    text = page("routing.md")
    rows = plot_budgets.budgets()
    assert f'alt="{plot_budgets.alt(rows)}"' in text
    extras = plot_budgets.budgets("all_extras")
    table = table_rows(text, r"(none|\d+)")
    assert table == [[r["budget"].removesuffix(" MB"), str(r["models"]), str(r["languages"]), str(e["languages"])]
                     for r, e in zip(rows, extras)]
    full = rows[0]["models"]
    at500 = next(r for r in rows if r["budget"] == "500 MB")
    at500_extras = next(r for r in extras if r["budget"] == "500 MB")
    assert full == RESULTS["routing"]["base"]["selection_models"]
    assert f"the {at500['languages']} languages ({at500_extras['languages']} with every\nextra)" in text
    assert f"so each language stays\nroutable: {rows[0]['languages']} on a base install, and {extras[0]['languages']} with every extra." in text
    assert f"non-commercial, {full} models" in text
    assert f"A 500 MB budget drops {full - at500['models']} of {full} models, but\nthose {full - at500['models']} include" in text


def test_detect_table():
    text = page("detect.md")
    for case in RESULTS["detect"]["galician_short_text"]:
        rows = table_rows(text, re.escape(f"`{case['input']}`"))
        assert len(rows) == 1, f"no table row for {case['input']!r}"
        assert rows[0][1] == str(case["length"]), case["input"]
        assert rows[0][2].split()[0] == f"`{case['detected']}`", case["input"]
        assert rows[0][3] == f"{case['confidence']:.2f}", case["input"]


def test_detect_model_table_equals_the_registry():
    from linguonnx.model_manager import list_models

    lid = list_models(kind="lid")
    rows = table_rows(page("detect.md"), r"`[^`]+`")
    shown = [r for r in rows if len(r) == 6]
    assert {r[0].strip("`") for r in shown} == set(lid)
    assert len(shown) == len(lid)
    for model_id, file, size, labels, precision, licence in shown:
        entry = lid[model_id.strip("`")]
        mb = entry["size_mb"]
        assert file == f"`{entry['onnx_file']}`", model_id
        assert size == (f"{mb / 1000:.2f} GB" if mb >= 1000 else f"{mb} MB"), model_id
        assert labels == str(entry["num_labels"]), model_id
        assert precision == entry["precision"], model_id
        assert licence == entry["license"], model_id


def test_detect_prose_numbers_equal_the_registry_and_the_code():
    from linguonnx.limits import MAX_DETECT_CHARS, MAX_LINE_TOKENS
    from linguonnx.model_manager import list_models

    lid = list_models(kind="lid")
    text = " ".join(page("detect.md").split())
    glot, glot_fp32 = lid["glotlid-int8"], lid["glotlid"]
    assert f"has {glot['num_labels']} language-script labels" in text
    assert f"{lid['lid176']['num_labels']} languages and only {lid['lid176-int8']['size_mb']} MB in int8" in text
    assert f"cover {lid['openlid-int8']['num_labels']} and {lid['openlid-v2-int8']['num_labels']} curated" in text
    assert f"{glot['size_mb']} MB against {glot_fp32['size_mb'] / 1000:.2f} GB for GlotLID" in text
    assert round(glot_fp32["size_mb"] / glot["size_mb"]) == 4
    assert f"Use `lid176` fp32 when {lid['lid176']['size_mb']} MB is affordable" in text
    assert f"{glot['num_labels']} labels yield" in text
    assert f"| characters per call | {MAX_DETECT_CHARS:,} |" in text
    assert f"| whitespace tokens per call | {MAX_LINE_TOKENS:,} |" in text
    assert f"MAX_LINE_SIZE" in text and MAX_LINE_TOKENS == 1024


def test_detect_afrolid_comparison_counts_equal_the_reference_file():
    rows = json.loads((ROOT / "test/data/afrolid_flores_reference.json").read_text(encoding="utf-8"))["rows"]
    languages = {row["flores"] for row in rows}
    text = " ".join(page("detect.md").split())
    assert f"on {len(rows)} FLORES-200 devtest sentences in {len(languages)} African languages" in text
    assert f"on all {len(rows)}, with probabilities within 1e-3" in text
    assert f"label on all {len(rows)}." in text


def test_index_figure_alt_text():
    assert f'alt="{plot_budgets.alt(plot_budgets.budgets())}"' in page("index.md")


def test_index_what_ships_counts_equal_the_registry():
    from collections import Counter

    from linguonnx.model_manager import list_models
    from linguonnx.translate import load_translator

    translate = list_models(kind="translate")
    precision = Counter(entry.get("precision") for entry in translate.values())
    models = {entry["hf_repo"] for entry in translate.values() if "hf_repo" in entry}
    rules = sum(1 for entry in translate.values() if entry.get("callable"))
    rows = dict(row[:2] for row in table_rows(page("index.md"), r"[A-Z][^|]*"))
    assert rows["Translation registry"] == (
        f"{len(translate)} entries: {precision['int8']} int8 and {precision['fp32']} fp32, "
        f"from {len(models)} models, and {rules} rule-based translators")
    assert rows["Language identification registry"] == f"{len(list_models(kind='lid'))} entries"
    routing = RESULTS["routing"]
    assert rows["Reachable languages"] == (
        f"{routing['base']['default_languages']} on a base install, "
        f"{routing['all_extras']['default_languages']} with every extra, over the default graph")
    assert len(load_translator(count_cached_as_free=False).available_languages) == routing["all_extras"]["default_languages"]
    assert (f"Together they reach {routing['base']['default_languages']} languages over the default graph "
            f"on a base install,\nand {routing['all_extras']['default_languages']} with every extra.") in page("models.md")


def test_routing_results_equal_a_fresh_count_from_the_registry():
    """The test extra installs every extra, so both conditions recount here."""
    assert benchmark.routing(base=True) == RESULTS["routing"]["base"]
    assert benchmark.routing() == RESULTS["routing"]["all_extras"]


def test_default_graph_size_in_models_md():
    base = RESULTS["routing"]["base"]
    assert (f"the whole default graph is {base['selection_models']} models and about\n"
            f"{round(base['selection_size_mb'] / 1000)} GB.") in page("models.md")


def test_opus_mt_model_count_in_models_md():
    from linguonnx.model_manager import list_models
    names = {model_id.removesuffix("-int8") for model_id in list_models(kind="translate")}
    count = sum(name.startswith("opus-mt-") for name in names)
    assert f"| `opus-mt-*` ({count}) |" in page("models.md")


NUMBER_WORDS = {14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen"}


def test_afl_model_count_in_licences_md_and_models_md():
    from linguonnx.model_manager import list_models
    translate = list_models(kind="translate")
    african = {model_id.removesuffix("-int8") for model_id in translate if model_id.lower().startswith(("m2m100_418m_", "m2m100_418m-"))}
    afl = {model_id.removesuffix("-int8") for model_id, entry in translate.items()
           if entry.get("license") == "AFL-3.0"}
    assert afl <= african
    word = NUMBER_WORDS[len(afl)]
    assert f"carried by {word} of the `m2m100_418M_*` African fine-tunes" in page("licences.md")
    assert f"African fine-tunes ({len(african)})" in page("models.md")
    assert f"AFL-3.0 for the other {word}." in page("models.md")


def test_the_reference_page_is_fresh():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "docs_reference.py"), "--check"],
                            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert result.returncode == 0, "run python scripts/docs_reference.py"


def test_the_pt_pt_converter_numbers_on_the_pages_are_those_of_the_result_file():
    """benchmarks/pt_variant/converter.json names the converter versions it ran with."""
    result = json.loads((ROOT / "benchmarks/pt_variant/converter.json").read_text(encoding="utf-8"))
    sentence = (f"With desacordo_ortografico {result['desacordo_ortografico']} and tugalex {result['tugalex']} it "
                f"changes {result['changed']} of the {result['sentences']} saved `pt-PT` outputs: European markers "
                f"go from {result['before']['PT']} to {result['after']['PT']}, and Brazilian markers from "
                f"{result['before']['BR']} to {result['after'].get('BR', 0)}")
    assert sentence in page("models.md").replace("\n", " ")
    assert (f"from {result['before']['PT']} to {result['after']['PT']} of {result['sentences']}"
            in page("translate.md").replace("\n", " "))


def test_a_fresh_converter_run_does_not_make_a_saved_output_more_brazilian(tmp_path):
    """The pair table is in tugalex and grows, so a fresh run is compared by direction, not by value."""
    import shutil
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import pt_variant_converter
    shutil.copy(ROOT / "benchmarks/pt_variant/results.tsv", tmp_path)
    fresh = pt_variant_converter.main(tmp_path)
    assert fresh["sentences"] == 30 and fresh["before"] == {"BR": 14, "PT": 10, "neither": 6}
    assert fresh["after"].get("BR", 0) < fresh["before"]["BR"] and fresh["after"]["PT"] > fresh["before"]["PT"]
