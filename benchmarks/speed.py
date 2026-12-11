"""Translation speed: ms per sentence on the default route of five en→X pairs.

Usage: LINGUONNX_THREADS=1 python benchmarks/speed.py [--out benchmarks/speed.json]
       python benchmarks/speed.py --argos   # in a venv with argos-translate; adds its rows

The sentences are ``speed_sentences.en.txt``: the first 50 lines of
``NTREX-128/newstest2019-src.eng.txt`` in https://github.com/MicrosoftTranslator/NTREX
at commit 468c6b69c7f6a75d31d4743d9daba2af566cc18d (CC-BY-SA-4.0).

For each precision (int8, fp32) the script loads the default translator and
measures the route that it picks, with ``num_beams`` 1 and 4. One untimed
warm-up sentence loads the models first. The script times each sentence and
writes the median and the p90 (nearest rank) in ms.
"""
import argparse
import json
import math
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENTENCES = HERE / "speed_sentences.en.txt"
SOURCE = ("NTREX-128 newstest2019-src.eng.txt, lines 1-50, "
          "MicrosoftTranslator/NTREX@468c6b69c7f6a75d31d4743d9daba2af566cc18d")
TARGETS = ["pt-PT", "pt-BR", "es", "fr", "de"]
PRECISIONS = ["int8", "fp32"]
BEAMS = [1, 4]


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def percentile(values, q):
    """Nearest-rank percentile, q in (0, 100]."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def measure(fn, sentences):
    """One untimed warm-up call, then the time of each sentence in ms."""
    fn(sentences[0])
    times = []
    for s in sentences:
        t0 = time.perf_counter()
        fn(s)
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(statistics.median(times), 1),
            "p90_ms": round(percentile(times, 90), 1), "sentences": len(times)}


def linguonnx_rows(sentences, threads, precisions=PRECISIONS, targets=TARGETS, load=None):
    if load is None:
        from linguonnx import load_translator as load
    rows = []
    for precision in precisions:
        tx = load(precision=precision, threads=threads)
        for tgt in targets:
            route = tx.route("en", tgt)
            for beams in BEAMS:
                row = {"package": "linguonnx", "src": "en", "tgt": tgt,
                       "precision": precision, "num_beams": beams,
                       "models": [h.model_id for h in route.hops]}
                row.update(measure(lambda s: tx.translate(s, route=route, num_beams=beams),
                                   sentences))
                print(row, flush=True)
                rows.append(row)
    return rows


def argos_rows(sentences):
    """argos-translate on the same sentences; pt-PT and pt-BR share its one en→pt package."""
    import argostranslate.package as ap
    import argostranslate.settings as settings
    import argostranslate.translate as at
    ap.update_package_index()
    rows = []
    for tgt in TARGETS:
        code = tgt.split("-")[0]
        if not any(p.from_code == "en" and p.to_code == code for p in ap.get_installed_packages()):
            pkg = next(p for p in ap.get_available_packages()
                       if p.from_code == "en" and p.to_code == code)
            ap.install_from_path(pkg.download())
        pkg = next(p for p in ap.get_installed_packages()
                   if p.from_code == "en" and p.to_code == code)
        row = {"package": "argos-translate", "version": version("argostranslate"),
               "src": "en", "tgt": tgt, "precision": "default", "num_beams": settings.beam_size,
               "models": [f"translate-en_{code}-{pkg.package_version}"]}
        row.update(measure(lambda s: at.translate(s, "en", code), sentences))
        print(row, flush=True)
        rows.append(row)
    return rows


SHARED = ["linguonnx_version", "cpu", "threads"]


def row_key(r):
    return (r["package"], r["tgt"], r["precision"], r["num_beams"])


def row_order(r):
    return (r["package"] != "linguonnx", TARGETS.index(r["tgt"]),
            str(r["precision"]), str(r["num_beams"]))


def table(data):
    """The markdown table of docs/speed.md."""
    lines = ["| Package | Pair | Precision | Beams | Models | Median ms | p90 ms |",
             "| --- | --- | --- | --- | --- | ---: | ---: |"]
    for r in data["rows"]:
        lines.append(f"| {r['package']} | {r['src']}→{r['tgt']} | {r['precision']} | "
                     f"{r['num_beams']} | {', '.join('`%s`' % m for m in r['models'])} | "
                     f"{r['median_ms']:.0f} | {r['p90_ms']:.0f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "speed.json"))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--argos", action="store_true",
                    help="measure argos-translate and replace its rows in --out")
    a = ap.parse_args(argv)
    sentences = SENTENCES.read_text(encoding="utf-8").splitlines()
    out = Path(a.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"rows": []}
    run = {"cpu": cpu_model(), "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if a.argos:
        import argostranslate.settings as settings
        rows = argos_rows(sentences)
        run["threads"] = settings.intra_threads
        data["argos_threads"] = {"inter": settings.inter_threads, "intra": settings.intra_threads}
    else:
        from linguonnx.translate.models import resolve_threads
        threads = resolve_threads()
        if threads is None:
            raise SystemExit("set LINGUONNX_THREADS, so that the runs compare")
        rows = linguonnx_rows(sentences, threads, a.precisions.split(","), a.targets.split(","))
        run.update(threads=threads, linguonnx_version=version("linguonnx"))
    for r in rows:
        r.update(run)
    new = {row_key(r) for r in rows}
    data["rows"] = sorted([r for r in data["rows"] if row_key(r) not in new] + rows, key=row_order)
    data.update(warmup=1, sentences={"count": len(sentences), "source": SOURCE})
    for key in SHARED:
        values = {json.dumps(r.get(key)) for r in data["rows"] if key in r}
        if len(values) == 1:
            data[key] = json.loads(values.pop())
        else:
            data.pop(key, None)
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"sentences in {len(sentences)}, rows out {len(rows)}")


if __name__ == "__main__":
    main()
