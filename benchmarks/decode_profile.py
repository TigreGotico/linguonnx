"""Where the time of one translation goes: ONNX Runtime run against the Python around it.

Usage: LINGUONNX_THREADS=1 python benchmarks/decode_profile.py [--model opus-mt-en-da] [--repeats 3]
       [--out benchmarks/decode_profile.json]

The script loads one fp32 bilingual model, translates the first 50 sentences of
``speed_sentences.en.txt`` with 1 and 4 beams, and times each part of the decode
loop with ``time.perf_counter``: the three graph runs, the beam reorder, the
log-softmax, and the rest of ``_step`` (feeds and cache dict). Everything else
is the loop itself, the tokenizer and the beam bookkeeping.

``floor_ms`` is the time of the graphs alone for the same decode: the median
run time of each graph times the number of its runs. Each setting repeats
``--repeats`` times and the file keeps the median repeat.
"""
import argparse
import json
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
SENTENCES = HERE / "speed_sentences.en.txt"
BEAMS = [1, 4]

from linguonnx.translate import decode  # noqa: E402
from speed import cpu_model  # noqa: E402


class Clock:
    """Seconds collected for each named part."""

    def __init__(self):
        self.parts = {}

    def add(self, name, seconds):
        self.parts.setdefault(name, []).append(seconds)

    def timed(self, name, fn):
        def run(*args, **kwargs):
            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            self.add(name, time.perf_counter() - t0)
            return result
        return run


class TimedSession:
    def __init__(self, session, name, clock):
        self._session = session
        self.run = clock.timed(name, session.run)

    def __getattr__(self, attribute):
        return getattr(self._session, attribute)


def instrument(clock):
    """Time the graph runs and the loop parts, in this process only."""
    init = decode.Seq2SeqDecoder.__init__

    def timed_init(self, encoder, first, past, *args, **kwargs):
        clock.decoder = self
        init(self, TimedSession(encoder, "run_encoder", clock),
             TimedSession(first, "run_decoder", clock),
             TimedSession(past, "run_decoder_with_past", clock), *args, **kwargs)

    decode.Seq2SeqDecoder.__init__ = timed_init
    decode.Seq2SeqDecoder._reorder = clock.timed("reorder", decode.Seq2SeqDecoder._reorder)
    decode.Seq2SeqDecoder._step = clock.timed("step_total", decode.Seq2SeqDecoder._step)
    decode._log_softmax = clock.timed("log_softmax", decode._log_softmax)


def one_pass(translate, sentences, clock):
    clock.parts.clear()
    t0 = time.perf_counter()
    for sentence in sentences:
        translate(sentence)
    wall = time.perf_counter() - t0
    runs = {n: sum(clock.parts.get(n, [])) for n in
            ("run_encoder", "run_decoder", "run_decoder_with_past")}
    steps = len(clock.parts["run_decoder_with_past"])
    floor = sum(statistics.median(clock.parts[n]) * len(clock.parts[n]) for n in runs
                if clock.parts.get(n))
    step_python = sum(clock.parts["step_total"]) - runs["run_decoder_with_past"]
    log_softmax = sum(clock.parts.get("log_softmax", []))
    reorder = sum(clock.parts.get("reorder", []))
    per = len(sentences)
    rows = {
        "wall_ms": wall / per * 1000,
        "onnxruntime_run_ms": sum(runs.values()) / per * 1000,
        "step_feeds_and_cache_dict_ms": step_python / per * 1000,
        "beam_reorder_ms": reorder / per * 1000,
        "log_softmax_ms": log_softmax / per * 1000,
        "floor_ms": floor / per * 1000,
        "decoder_steps_per_sentence": steps / per,
        "median_past_run_ms": statistics.median(clock.parts["run_decoder_with_past"]) * 1000,
    }
    rows["other_python_ms"] = (rows["wall_ms"] - rows["onnxruntime_run_ms"]
                               - rows["step_feeds_and_cache_dict_ms"]
                               - rows["beam_reorder_ms"] - rows["log_softmax_ms"])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opus-mt-en-da")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(HERE / "decode_profile.json"))
    a = ap.parse_args(argv)
    sentences = SENTENCES.read_text(encoding="utf-8").splitlines()[:50]

    from linguonnx import load_translator
    translator = load_translator(precision="fp32")
    src, tgt = a.model.split("-")[-2:]
    route = translator.route(src, tgt)
    assert [h.model_id for h in route.hops] == [a.model], route.hops

    from linguonnx.model_manager import registry_entry
    clock = Clock()
    instrument(clock)
    result = {"model": a.model, "precision": "fp32", "sentences": len(sentences),
              "repeats": a.repeats, "linguonnx_version": version("linguonnx"),
              "cpu": cpu_model(), "settings": []}
    translator.translate(sentences[0], route=route, num_beams=1)
    decoder = clock.decoder
    result["graphs_in_registry"] = sorted(registry_entry(a.model, kind="translate")["graphs"].values())
    result["cache_inputs_of_decoder_with_past"] = len(decoder._cache_names)
    result["cache_inputs_the_graph_returns"] = len(decoder._refreshed)
    for beams in BEAMS:
        translate = lambda s: translator.translate(s, route=route, num_beams=beams)  # noqa: E731
        translate(sentences[0])
        passes = [one_pass(translate, sentences, clock) for _ in range(a.repeats)]
        median = sorted(passes, key=lambda p: p["wall_ms"])[len(passes) // 2]
        row = {"num_beams": beams, "wall_ms_of_each_repeat": [round(p["wall_ms"], 1) for p in passes]}
        row.update({k: round(v, 2) for k, v in median.items()})
        row["share_percent"] = {k[:-3]: round(100 * median[k] / median["wall_ms"], 1) for k in (
            "onnxruntime_run_ms", "step_feeds_and_cache_dict_ms", "beam_reorder_ms",
            "log_softmax_ms", "other_python_ms", "floor_ms")}
        result["settings"].append(row)
        print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
