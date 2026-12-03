"""Every routing change must update test/data/route_snapshot.tsv on purpose."""
import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import route_snapshot  # noqa: E402


def test_routes_match_committed_snapshot(monkeypatch):
    monkeypatch.delenv("LINGUONNX_MAX_MODEL_MB", raising=False)
    monkeypatch.delenv("LINGUONNX_MAX_DOWNLOAD_MB", raising=False)
    old = route_snapshot.SNAPSHOT.read_text(encoding="utf-8")
    new = route_snapshot.build()
    diff = "".join(difflib.unified_diff(
        old.splitlines(True), new.splitlines(True), "committed", "current"))
    assert old == new, (
        f"\n{diff}\nRun scripts/route_snapshot.py to update "
        "after you check every changed row.")


def test_snapshot_is_lf_only():
    assert b"\r" not in route_snapshot.SNAPSHOT.read_bytes()
