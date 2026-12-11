"""Each NTREX chrF number in docs/routing.md equals its row in benchmarks/ntrex.tsv."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import ntrex  # noqa: E402

with open(ROOT / "benchmarks/ntrex.tsv", encoding="utf-8", newline="") as f:
    ROWS = list(csv.DictReader(f, delimiter="\t"))
DOCS = (ROOT / "docs/routing.md").read_text(encoding="utf-8")
FAMILY = {"opus-mt": "opus-mt-", "m2m100-418M": "m2m100-418M-int8", "IndicTrans2": "indictrans2-"}


def chrf(src, tgt, prefix):
    found = [r["chrF"] for r in ROWS
             if (r["src"], r["tgt"]) == (src, tgt) and r["route"].startswith(prefix)]
    assert len(found) == 1, (src, tgt, prefix, found)
    return found[0]


def test_one_row_per_pair_and_model():
    assert {(r["src"], r["tgt"], r["route"]) for r in ROWS} == {
        (*p.split("-"), m) for p, models in ntrex.PAIRS.items() for m in models}
    assert {r["rows"] for r in ROWS} == {"100"}
    assert len({(r["linguonnx_version"], r["ntrex_commit"]) for r in ROWS}) == 1
    assert all(r["linguonnx_version"] and r["ntrex_commit"] for r in ROWS)


def test_indic_table():
    cells = re.findall(r"^\| `(\w+) -> (\w+)` \| (\S+) \| ([\d.]+) \| ([\d.]+) \|$", DOCS, re.M)
    assert len(cells) == 16
    for src, tgt, other, other_chrf, it2_chrf in cells:
        assert chrf(src, tgt, FAMILY[other]) == other_chrf, (src, tgt, other)
        assert chrf(src, tgt, FAMILY["IndicTrans2"]) == it2_chrf, (src, tgt)


def test_estonian_sentence():
    m = re.search(r"`en -> et` ([\d.]+) against ([\d.]+), and `et -> en` ([\d.]+) against (\d+\.\d)", DOCS)
    assert m, "the TartuNLP sentence changed shape"
    smugri, opus = "m2m100-418M-smugri", "opus-mt-"
    assert m.groups() == (chrf("en", "et", smugri), chrf("en", "et", opus),
                          chrf("et", "en", smugri), chrf("et", "en", opus))


def test_figure_alt_text():
    m = re.search(r"higher chrF than the other model on all (\d+) pairs, by ([\d.]+) points on "
                  r"(\w+) -> (\w+) to ([\d.]+) points on (\w+) -> (\w+)\]\(img/ntrex\.png\)", DOCS)
    assert m, "the NTREX figure alt text changed shape"
    gaps = sorted((float(chrf(r["src"], r["tgt"], FAMILY["IndicTrans2"])) - float(r["chrF"]),
                   r["src"], r["tgt"]) for r in ROWS
                  if r["route"].startswith(("opus-mt-", "m2m100-418M-int8"))
                  and any(x["route"].startswith("indictrans2-") and (x["src"], x["tgt"]) == (r["src"], r["tgt"])
                          for x in ROWS))
    assert gaps[0][0] > 0
    assert m.groups() == (str(len(gaps)), f"{gaps[-1][0]:.1f}", gaps[-1][1], gaps[-1][2],
                          f"{gaps[0][0]:.1f}", gaps[0][1], gaps[0][2])
