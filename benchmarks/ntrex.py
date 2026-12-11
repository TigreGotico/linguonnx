"""Translation quality on NTREX-128: chrF of the old and the new model of each pair.

Usage: python benchmarks/ntrex.py NTREX_DIR OUT.tsv [--rows 100] [--pairs mr-en,en-ml]
NTREX_DIR is a clone of https://github.com/MicrosoftTranslator/NTREX.
The script pins each model with ``load_translator(models=[...])``.
Score: chrF2 over the corpus (sacrebleu, char order 6, word order 0, beta 2).
A row that fails counts as an empty hypothesis in the score and in ``errors``.
The time per row starts after one warm-up row, so a model load or download is outside it.
chrF needs ``sacrebleu``, which is not a dependency of linguonnx.
"""
import argparse
import csv
import subprocess
import time
from importlib.metadata import version

FILES = {
    "en": "eng_Latn", "pt": "por_Latn", "es": "spa_Latn", "fr": "fra_Latn",
    "it": "ita_Latn", "de": "deu_Latn", "nl": "nld_Latn", "hi": "hin_Deva",
    "bn": "ben_Beng", "mr": "mar_Deva", "ml": "mal_Mlym", "pa": "pan_Guru",
    "gu": "guj_Gujr", "kn": "kan_Knda", "ta": "tam_Taml", "ur": "urd_Arab",
    "et": "est_Latn",
}
IT2_TO_EN = "indictrans2-indic-en-dist-200M-int8"
IT2_FROM_EN = "indictrans2-en-indic-dist-200M-int8"
# Each pair of the NTREX tables in docs/routing.md, with the models it compares.
PAIRS = {
    "en-hi": ["opus-mt-en-hi-int8", IT2_FROM_EN],
    "hi-en": ["opus-mt-hi-en-int8", IT2_TO_EN],
    "en-ur": ["opus-mt-en-ur-int8", IT2_FROM_EN],
    "ur-en": ["opus-mt-ur-en-int8", IT2_TO_EN],
    "en-mr": ["opus-mt-en-mr-int8", IT2_FROM_EN],
    "mr-en": ["opus-mt-mr-en-int8", IT2_TO_EN],
    "en-ml": ["opus-mt-en-ml-int8", IT2_FROM_EN],
    "ml-en": ["opus-mt-ml-en-int8", IT2_TO_EN],
    "bn-en": ["opus-mt-bn-en-int8", IT2_TO_EN],
    "pa-en": ["opus-mt-pa-en-int8", IT2_TO_EN],
    "en-gu": ["m2m100-418M-int8", IT2_FROM_EN],
    "gu-en": ["m2m100-418M-int8", IT2_TO_EN],
    "en-kn": ["m2m100-418M-int8", IT2_FROM_EN],
    "kn-en": ["m2m100-418M-int8", IT2_TO_EN],
    "en-ta": ["m2m100-418M-int8", IT2_FROM_EN],
    "ta-en": ["m2m100-418M-int8", IT2_TO_EN],
    "en-et": ["opus-mt-en-et-int8", "m2m100-418M-smugri-int8"],
    "et-en": ["opus-mt-et-en-int8", "m2m100-418M-smugri-int8"],
}
HEADER = ["package", "src", "tgt", "rows", "chrF", "ms_per_row", "route", "errors",
          "linguonnx_version", "ntrex_commit"]


def read_ntrex(root, lang, n):
    code = FILES[lang][:3]
    # English is the source side of NTREX-128; every other language is a reference.
    kind = "src" if code == "eng" else "ref"
    with open(f"{root}/NTREX-128/newstest2019-{kind}.{code}.txt", encoding="utf-8") as f:
        return f.read().splitlines()[:n]


def chrf(hyp, ref):
    try:
        import sacrebleu
    except ImportError:
        raise SystemExit("chrF needs sacrebleu: uv pip install sacrebleu")
    return sacrebleu.metrics.CHRF(char_order=6, word_order=0, beta=2).corpus_score(hyp, [ref]).score


def linguonnx_translator():
    """Return translate(model, text, src, tgt, beams) over pinned models."""
    from linguonnx import load_translator
    loaded = {}

    def translate(model, text, src, tgt, beams=None):
        if model not in loaded:
            loaded[model] = load_translator(models=[model])
        return loaded[model].translate(text, src=src, tgt=tgt, num_beams=beams)
    return translate


def timed(fn, sources):
    """Translate each source; return (hypotheses, ms per row, errors).

    One untimed warm-up call loads the model first, so the load is outside the time."""
    try:
        fn(sources[0])
    except Exception:
        pass
    hyp, errors = [], 0
    t0 = time.perf_counter()
    for s in sources:
        try:
            hyp.append(fn(s))
        except Exception:
            hyp.append("")
            errors += 1
    return hyp, (time.perf_counter() - t0) / len(sources) * 1000, errors


def run(root, pairs, n, out, translate, score=chrf, version="", commit=""):
    rows_in = rows_out = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(HEADER)
        for pair, models in pairs.items():
            src, tgt = pair.split("-")
            sources, refs = read_ntrex(root, src, n), read_ntrex(root, tgt, n)
            for model in models:
                rows_in += len(sources)
                hyp, ms, errors = timed(
                    lambda s: translate(model, s, src, tgt), sources)
                rows_out += len(hyp) - errors
                w.writerow(["linguonnx", src, tgt, len(hyp), f"{score(hyp, refs):.1f}",
                            f"{ms:.0f}", model, errors, version, commit])
                f.flush()
    print(f"rows in {rows_in}, rows out {rows_out}")
    return rows_in, rows_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ntrex_dir")
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--pairs", default=",".join(PAIRS))
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", a.ntrex_dir, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    run(a.ntrex_dir, {p: PAIRS[p] for p in a.pairs.split(",")}, a.rows, a.out,
        linguonnx_translator(), version=version("linguonnx"), commit=commit)
