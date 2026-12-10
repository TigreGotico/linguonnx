"""Translation speed: ms per sentence for int8 and fp32, greedy and beam 4.

Usage: python benchmarks/speed.py NTREX_DIR OUT.tsv [--rows 20] [--pairs en-pt,en-nl]
The script also measures argos-translate when it is installed, as a reference.
chrF needs ``sacrebleu``. Neither package is a dependency of linguonnx.
"""
import argparse
import csv
import json
from importlib.metadata import version
from importlib.resources import files

from ntrex import HEADER, chrf, linguonnx_translator, read_ntrex, timed

PAIRS = ["en-pt", "en-nl", "en-fr", "en-de", "en-it"]
BEAMS = [1, 4]
COLUMNS = HEADER + ["precision", "beams", "threads", "version"]


def registry():
    return json.loads(files("linguonnx").joinpath("model_index/translate.json").read_text())


def variants(src, tgt, reg):
    """The opus-mt models of a pair in the registry, as (model id, precision)."""
    base = f"opus-mt-{src}-{tgt}"
    return [(m, reg[m]["precision"]) for m in (base + "-int8", base) if m in reg]


def argos_translator():
    """Return translate(text, src, tgt) for argos-translate, or None if it is not installed."""
    try:
        import argostranslate.package as ap
        import argostranslate.translate as at
    except ImportError:
        return None
    ap.update_package_index()
    available = ap.get_available_packages()

    def translate(text, src, tgt):
        if not any(p.from_code == src and p.to_code == tgt for p in ap.get_installed_packages()):
            ap.install_from_path(next(p for p in available
                                      if p.from_code == src and p.to_code == tgt).download())
        return at.translate(text, src, tgt)
    return translate


def run(root, pairs, n, out, translate, argos=None, reg=None, score=chrf):
    reg = registry() if reg is None else reg
    from linguonnx.translate.models import resolve_threads
    threads = resolve_threads()
    threads = "unset" if threads is None else threads
    ver = version("linguonnx")
    rows_in = rows_out = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)

        def measure(package, fn, route, precision, beams):
            nonlocal rows_in, rows_out
            rows_in += len(sources)
            hyp, ms, errors = timed(fn, sources)
            rows_out += len(hyp) - errors
            w.writerow([package, src, tgt, len(hyp), f"{score(hyp, refs):.1f}", f"{ms:.0f}",
                        route, errors, precision, beams, threads, ver])
            f.flush()

        for pair in pairs:
            src, tgt = pair.split("-")
            sources, refs = read_ntrex(root, src, n), read_ntrex(root, tgt, n)
            for model, precision in variants(src, tgt, reg):
                for beams in BEAMS:
                    measure("linguonnx", lambda s: translate(model, s, src, tgt, beams),
                            model, precision, beams)
            if argos:
                measure("argos-translate", lambda s: argos(s, src, tgt), "", "", "")
    print(f"rows in {rows_in}, rows out {rows_out}")
    return rows_in, rows_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ntrex_dir")
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--pairs", default=",".join(PAIRS))
    a = ap.parse_args()
    run(a.ntrex_dir, a.pairs.split(","), a.rows, a.out, linguonnx_translator(),
        argos_translator())
