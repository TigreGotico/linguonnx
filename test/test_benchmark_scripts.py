"""benchmarks/ntrex.py and benchmarks/speed.py, offline with a stub translator."""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import ntrex  # noqa: E402
import speed  # noqa: E402

LINES = {"en": ["one", "two", "three"], "mr": ["ek", "don", "teen"], "pt": ["um", "dois", "três"]}


def fake_ntrex(root):
    for lang, lines in LINES.items():
        code = ntrex.FILES[lang]
        d = root / "data" / code
        d.mkdir(parents=True)
        (d / f"newstest2019-ref.{code[:3]}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    assert ntrex.run(root, {"mr-en": ["old", "new-broken"]}, 2, out, stub, exact_share) == (4, 3)
    assert "rows in 4, rows out 3" in capsys.readouterr().out
    rows = read(out)
    assert list(rows[0]) == ntrex.HEADER
    assert [(r["package"], r["src"], r["tgt"], r["rows"], r["chrF"], r["route"], r["errors"])
            for r in rows] == [("linguonnx", "mr", "en", "2", "0.0", "old", "0"),
                               ("linguonnx", "mr", "en", "2", "0.0", "new-broken", "1")]


def test_speed(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("LINGUONNX_THREADS", raising=False)
    root = fake_ntrex(tmp_path / "ntrex")
    out = tmp_path / "speed.tsv"
    reg = {"opus-mt-en-pt-int8": {"precision": "int8"}, "opus-mt-en-pt": {"precision": "fp32"}}
    argos = lambda text, src, tgt: LINES[tgt][LINES[src].index(text)]  # noqa: E731
    assert speed.run(root, ["en-pt"], 3, out, stub, argos, reg, exact_share) == (15, 15)
    assert "rows in 15, rows out 15" in capsys.readouterr().out
    rows = read(out)
    assert [(r["package"], r["route"], r["precision"], r["beams"], r["rows"], r["chrF"])
            for r in rows] == [
        ("linguonnx", "opus-mt-en-pt-int8", "int8", "1", "3", "0.0"),
        ("linguonnx", "opus-mt-en-pt-int8", "int8", "4", "3", "0.0"),
        ("linguonnx", "opus-mt-en-pt", "fp32", "1", "3", "0.0"),
        ("linguonnx", "opus-mt-en-pt", "fp32", "4", "3", "0.0"),
        ("argos-translate", "", "", "", "3", "100.0")]
    assert {r["version"] for r in rows} == {speed.version("linguonnx")}
    assert all(r["threads"] == "unset" for r in rows)
    monkeypatch.setenv("LINGUONNX_THREADS", "2")
    speed.run(root, ["en-pt"], 3, out, stub, argos, reg, exact_share)
    assert all(r["threads"] == "2" for r in read(out))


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
