"""benchmarks/ntrex.py and benchmarks/speed.py, offline with stub translators."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import ntrex  # noqa: E402
import speed  # noqa: E402

LINES = {"en": ["one", "two", "three"], "mr": ["ek", "don", "teen"], "pt": ["um", "dois", "três"]}


def fake_ntrex(root):
    for lang, lines in LINES.items():
        code = ntrex.FILES[lang][:3]
        d = root / "NTREX-128"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"newstest2019-{'src' if code == 'eng' else 'ref'}.{code}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def stub(model, text, src, tgt, beams=None):
    if model.endswith("broken") and text == LINES[src][0]:
        raise RuntimeError("stub failure")
    return f"{model}|{beams}|{text}"


def exact_share(hyp, ref):
    """Stand-in for chrF: percent of rows whose suffix equals the reference."""
    return 100 * sum(h.split("|")[-1] == r for h, r in zip(hyp, ref)) / len(ref)


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_ntrex(tmp_path, capsys):
    root = fake_ntrex(tmp_path / "ntrex")
    out = tmp_path / "ntrex.tsv"
    assert ntrex.run(root, {"mr-en": ["old", "new-broken"]}, 2, out, stub, exact_share,
                    version="1.0", commit="abc") == (4, 3)
    assert "rows in 4, rows out 3" in capsys.readouterr().out
    rows = read(out)
    assert list(rows[0]) == ntrex.HEADER
    assert [(r["package"], r["src"], r["tgt"], r["rows"], r["chrF"], r["route"], r["errors"],
             r["linguonnx_version"], r["ntrex_commit"])
            for r in rows] == [("linguonnx", "mr", "en", "2", "0.0", "old", "0", "1.0", "abc"),
                               ("linguonnx", "mr", "en", "2", "0.0", "new-broken", "1", "1.0", "abc")]


class _Hop:
    def __init__(self, model_id):
        self.model_id = model_id


class _Route:
    def __init__(self, *models):
        self.hops = tuple(_Hop(m) for m in models)


class _StubTranslator:
    def __init__(self, precision, threads):
        self.precision, self.threads = precision, threads

    def route(self, src, tgt):
        return _Route(f"{src}-{tgt}-{self.precision}")

    def translate(self, text, route, num_beams):
        return text


def test_speed_rows():
    loads = []

    def load(precision, threads):
        loads.append((precision, threads))
        return _StubTranslator(precision, threads)
    rows = speed.linguonnx_rows(["a", "b", "c"], 1, ["int8"], ["pt-PT", "de"], load)
    assert loads == [("int8", 1)]
    assert [(r["tgt"], r["num_beams"], r["models"], r["sentences"]) for r in rows] == [
        ("pt-PT", 1, ["en-pt-PT-int8"], 3), ("pt-PT", 4, ["en-pt-PT-int8"], 3),
        ("de", 1, ["en-de-int8"], 3), ("de", 4, ["en-de-int8"], 3)]


def test_percentile_is_nearest_rank():
    values = list(range(1, 11))
    assert speed.percentile(values, 90) == 9
    assert speed.percentile(values, 50) == 5
    assert speed.percentile([7], 90) == 7


def test_fifty_fixed_sentences():
    lines = speed.SENTENCES.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50 and all(lines)
    assert lines[0] == "Welsh AMs worried about 'looking like muppets'"


def test_docs_table_matches_speed_json():
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "benchmarks" / "speed.json").read_text(encoding="utf-8"))
    docs = (root / "docs" / "speed.md").read_text(encoding="utf-8")
    assert speed.table(data) in docs
    assert {(r["tgt"], r["precision"], r["num_beams"]) for r in data["rows"]
            if r["package"] == "linguonnx"} == {
        (t, p, b) for t in speed.TARGETS for p in speed.PRECISIONS for b in speed.BEAMS}
    assert data["threads"] == 1


def test_load_is_outside_the_timed_window():
    loaded = set()

    def slow_load(text):
        if not loaded:
            loaded.add(1)
            time.sleep(0.5)
        return text
    hyp, ms, errors = ntrex.timed(slow_load, ["a", "b"])
    assert (hyp, errors) == (["a", "b"], 0)
    assert ms < 100


def test_merge_keeps_top_level_keys_and_records_each_run(tmp_path, monkeypatch):
    out = tmp_path / "speed.json"
    old = {"argos_threads": {"inter": 1, "intra": 1}, "threads": 2, "rows": [
        {"package": "argos-translate", "src": "en", "tgt": "de", "precision": "default",
         "num_beams": 4, "models": ["a"], "median_ms": 1.0, "p90_ms": 1.0, "sentences": 1,
         "threads": 2, "cpu": "other", "measured_at": "x"}]}
    out.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setenv("LINGUONNX_THREADS", "1")
    rows = speed.linguonnx_rows
    monkeypatch.setattr(speed, "linguonnx_rows",
                        lambda s, t, p, g: rows(s, t, p, g, _StubTranslator))
    monkeypatch.setattr(speed, "cpu_model", lambda: "test cpu")
    speed.main(["--out", str(out), "--precisions", "int8", "--targets", "de"])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["argos_threads"] == {"inter": 1, "intra": 1}
    new = [r for r in data["rows"] if r["package"] == "linguonnx"]
    assert len(new) == 2
    assert all(r["threads"] == 1 and r["cpu"] == "test cpu" and r["measured_at"]
               and r["linguonnx_version"] == speed.version("linguonnx") for r in new)
    assert "threads" not in data and "cpu" not in data
    assert data["linguonnx_version"] == speed.version("linguonnx")
