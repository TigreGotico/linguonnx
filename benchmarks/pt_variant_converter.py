"""What does the pt-BR -> pt-PT word converter change in saved pt-PT output?

Usage: python benchmarks/pt_variant_converter.py benchmarks/pt_variant   (from the repo root)
Reads results.tsv (the opus-mt-en-pt output of pt_variant.py), runs the three
steps of the desacordo-pt-PT registry entry (convert_vocabulary, convert,
convert_grammar) on each pt-PT row and writes converter.tsv and converter.json.
No model runs. The pair table of the converter is in tugalex, so the result
follows the installed versions; the JSON names them.
"""
import csv
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from desacordo_ortografico import convert, convert_grammar, convert_vocabulary

sys.path.insert(0, str(Path(__file__).parent))
from pt_variant import CASES, classify


def main(out_dir):
    out_dir = Path(out_dir)
    cases = {english: (pt, br) for english, _, pt, br in CASES}
    with open(out_dir / "results.tsv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["tgt"] == "pt-PT"]
    before, after, out = Counter(), Counter(), []
    for r in rows:
        converted = convert_vocabulary(r["output"], "pt-BR", "pt-PT")
        converted = convert(converted, "ao1990-br", "ao1990-pt")
        converted = convert_grammar(converted, "pt-BR", "pt-PT")
        was, now = (classify(text, *cases[r["english"]]) for text in (r["output"], converted))
        before[was] += 1
        after[now] += 1
        out.append((r["id"], r["output"], converted, was, now))
    with open(out_dir / "converter.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "output", "converted", "class", "converted_class"])
        w.writerows(out)
    summary = {"desacordo_ortografico": version("desacordo_ortografico"), "tugalex": version("tugalex"),
               "sentences": len(rows), "changed": sum(o[1] != o[2] for o in out),
               "before": dict(sorted(before.items())), "after": dict(sorted(after.items()))}
    (out_dir / "converter.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows in, {len(out)} out\n{json.dumps(summary, indent=2)}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1])
