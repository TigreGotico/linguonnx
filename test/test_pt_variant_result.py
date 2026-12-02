"""The committed pt-BR and pt-PT measurement is self-consistent."""
import csv
import json
from collections import Counter
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "pt_variant"


def read_rows(directory=DIR):
    with open(directory / "results.tsv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def recount(rows):
    counts = {"pt-BR": Counter(), "pt-PT": Counter()}
    for r in rows:
        counts[r["tgt"]][r["class"]] += 1
    return {tgt: dict(c) for tgt, c in counts.items()}


def summary(directory=DIR):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def test_summary_counts_equal_recount():
    assert recount(read_rows()) == summary()["counts"]


def test_thirty_sentences_two_targets():
    rows = read_rows()
    assert len(rows) == 60
    assert summary()["sentences"] == 30
    for tgt in ("pt-BR", "pt-PT"):
        assert sorted(int(r["id"]) for r in rows if r["tgt"] == tgt) == list(range(1, 31))


def test_recorded_counts():
    counts = recount(read_rows())
    assert counts["pt-BR"].get("PT", 0) == 0
    assert counts["pt-BR"]["BR"] >= 27
    assert counts["pt-PT"]["PT"] == 10
    assert counts["pt-PT"]["BR"] == 17


def test_edited_class_is_detected(tmp_path):
    (tmp_path / "summary.json").write_text((DIR / "summary.json").read_text(encoding="utf-8"), encoding="utf-8")
    lines = (DIR / "results.tsv").read_text(encoding="utf-8").splitlines()
    first_pt = next(i for i, line in enumerate(lines) if line.endswith("\tPT"))
    lines[first_pt] = lines[first_pt][:-2] + "BR"
    (tmp_path / "results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert recount(read_rows(tmp_path)) != summary(tmp_path)["counts"]
