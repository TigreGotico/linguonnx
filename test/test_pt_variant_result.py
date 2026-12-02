"""The committed Portuguese variant measurement is self-consistent."""
import csv
import json
from collections import Counter
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "pt_variant"
RUNS = [DIR, *sorted(p for p in DIR.iterdir() if p.is_dir())]


def read_rows(directory):
    with open(directory / "results.tsv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def recount(rows):
    counts = {}
    for r in rows:
        counts.setdefault(r["tgt"], Counter())[r["class"]] += 1
    return {tgt: dict(c) for tgt, c in counts.items()}


def summary(directory):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def test_three_models_measured():
    assert [summary(d)["model"] for d in RUNS] == [
        "opus-mt-en-pt-int8", "m2m100-418M-int8", "nos-coda_iacobus-en-pt-int8"]


def test_summary_counts_equal_recount_for_every_model():
    for d in RUNS:
        assert recount(read_rows(d)) == summary(d)["counts"], d.name


def test_thirty_sentences_per_target():
    for d in RUNS:
        rows = read_rows(d)
        for tgt in summary(d)["counts"]:
            assert sorted(int(r["id"]) for r in rows if r["tgt"] == tgt) == list(range(1, 31)), d.name


def test_opus_counts():
    counts = recount(read_rows(DIR))
    assert counts["pt-BR"] == {"BR": 24, "neither": 6}
    assert counts["pt-PT"] == {"PT": 10, "BR": 14, "neither": 6}


def test_other_models_counts():
    assert recount(read_rows(DIR / "m2m100-418M-int8")) == {"pt": {"BR": 18, "PT": 2, "neither": 10}}
    nos = recount(read_rows(DIR / "nos-coda_iacobus-en-pt-int8"))
    assert nos["pt-BR"] == nos["pt-PT"] == {"BR": 16, "neither": 14}
    assert sum("<unk>" in r["output"] for r in read_rows(DIR / "nos-coda_iacobus-en-pt-int8")) == 26


def test_edited_class_is_detected(tmp_path):
    (tmp_path / "summary.json").write_text((DIR / "summary.json").read_text(encoding="utf-8"), encoding="utf-8")
    lines = (DIR / "results.tsv").read_text(encoding="utf-8").splitlines()
    first_pt = next(i for i, line in enumerate(lines) if line.endswith("\tPT"))
    lines[first_pt] = lines[first_pt][:-2] + "BR"
    (tmp_path / "results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert recount(read_rows(tmp_path)) != summary(tmp_path)["counts"]
