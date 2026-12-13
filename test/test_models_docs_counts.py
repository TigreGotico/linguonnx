"""Numbers on docs/models.md, recomputed from the committed registry and benchmark files. No network."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = " ".join((ROOT / "docs" / "models.md").read_text(encoding="utf-8").split())
REGISTRY = json.loads((ROOT / "linguonnx/model_index/translate.json").read_text(encoding="utf-8"))
PT_VARIANT = ROOT / "benchmarks" / "pt_variant"

PLANNING_FACTOR = 2
HOST_MB = 12 * 1024


def madlad_entries(precision):
    return {k: v for k, v in REGISTRY.items() if v.get("arch") == "madlad" and v["precision"] == precision}


def test_madlad_language_count():
    assert len(REGISTRY["madlad400-3b-mt-int8"]["languages"]) == 447
    assert "cover all 447 MADLAD languages" in DOC


def test_madlad_size_range():
    int8 = {v["size_mb"] for v in madlad_entries("int8").values()}
    fp32 = {v["size_mb"] for v in madlad_entries("fp32").values()}
    assert int8 == {4945}
    assert max(fp32) == 19747
    assert DOC.count("4.95 GB – 19.7 GB") == 2


def test_largest_int8_model_under_the_1300_mb_cap_is_1207_mb():
    assert max(v["size_mb"] for v in REGISTRY.values()
               if v.get("precision") == "int8" and v["size_mb"] <= 1300) == 1207


def test_memory_sizing_table_follows_the_planning_factor():
    madlad, largest = 4945, 1207
    one = PLANNING_FACTOR * madlad
    assert one == 9890
    assert f"One MADLAD in flight needs 2 x 4945 = **{one} MB**" in DOC
    assert f"that leaves about {(HOST_MB - one) / 1024:.1f} GiB" in DOC
    assert f"a *second* concurrent MADLAD needs {2 * one} MB in total" in DOC
    a500 = PLANNING_FACTOR * (500 + madlad)
    assert f"`2 x (500 + 4945)` = {a500} MB" in DOC
    b3 = PLANNING_FACTOR * (1500 + 3 * largest)
    assert f"`2 x (1500 + 3 x 1207)` = {b3} MB" in DOC
    b2 = PLANNING_FACTOR * (1500 + 2 * largest)
    assert f"comfortable {b2 / 1024:.1f} GiB ({b2} MB)" in DOC
    assert max(one, a500, b3) < HOST_MB < 2 * one


def test_no_unmeasured_memory_ratio_on_the_page():
    for number in ("1.84", "3.7x", "2161", "9081", "18.3 GB", "40 threads", "280-repo"):
        assert number not in DOC, number


def test_pt_variant_unk_and_class_counts():
    nos = list(csv.DictReader((PT_VARIANT / "nos-coda_iacobus-en-pt-int8" / "results.tsv").open(encoding="utf-8"),
                              delimiter="\t"))
    for tgt in ("pt-BR", "pt-PT"):
        assert sum("<unk>" in r["output"] for r in nos if r["tgt"] == tgt) == 13
    assert "`<unk>` in 13 of 30 sentences for each target" in DOC
    m2m = list(csv.DictReader((PT_VARIANT / "m2m100-418M-int8" / "results.tsv").open(encoding="utf-8"),
                              delimiter="\t"))
    assert Counter(r["class"] for r in m2m) == {"BR": 18, "PT": 2, "neither": 10}
    assert "For `pt`: 18 Brazilian, 2 European." in DOC
