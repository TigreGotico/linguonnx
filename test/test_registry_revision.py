"""Every Hub-hosted registry entry pins the Hub commit it was crawled at."""

import json
import re
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from linguonnx import model_manager

REPO_ROOT = Path(__file__).resolve().parent.parent
REVISIONS_PATH = REPO_ROOT / "test" / "data" / "hub_revisions.json"
SHA = re.compile(r"[0-9a-f]{40}")
FAKE_ONNX_BYTES = b"\x9a\x06\x00"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from registry import card_parse, hub, tables, write  # noqa: E402

HUB_ENTRIES = {
    (kind, model_id): entry
    for kind in ("translate", "lid")
    for model_id, entry in model_manager.list_models(kind=kind).items()
    if "hf_repo" in entry}


def test_every_hub_entry_has_a_40_hex_revision():
    with_revision = [key for key, entry in HUB_ENTRIES.items()
                     if SHA.fullmatch(entry.get("revision", ""))]
    print(f"hub entries: {len(HUB_ENTRIES)}, with revision: {len(with_revision)}")
    assert len(HUB_ENTRIES) > 400
    assert len(with_revision) == len(HUB_ENTRIES)


def test_loading_a_registry_entry_downloads_at_its_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(model_manager, "MODELS_DIR", tmp_path)
    blob = tmp_path / "blob"
    blob.write_bytes(FAKE_ONNX_BYTES)
    entry = model_manager.list_models(kind="lid")["glotlid-int8"]
    with patch("linguonnx.model_manager.hf_hub_download",
               return_value=str(blob)) as mock_dl:
        model_manager.ensure_model_files("glotlid-int8", enforce_budget=False)
    assert mock_dl.call_args.kwargs["revision"] == entry["revision"]
    assert SHA.fullmatch(mock_dl.call_args.kwargs["revision"])


def test_build_stamps_the_hub_sha_on_each_entry(monkeypatch):
    sha = "ab" * 20
    monkeypatch.setattr(hub, "list_repos",
                        lambda: [{"id": "OpenVoiceOS-Model-Exports/x-onnx"}])
    monkeypatch.setattr(hub, "repo_detail",
                        lambda repo_id: {"sha": sha, "siblings": []})
    monkeypatch.setattr(card_parse, "classify", lambda files, config: "translate")
    monkeypatch.setattr(card_parse, "translate_entries",
                        lambda repo_id, detail, readme:
                        {"x": {"hf_repo": repo_id}})
    translate, _, _, _ = write.build()
    assert translate["x"]["revision"] == sha


def test_pinned_crawl_reads_the_listing_and_files_at_the_sha(monkeypatch):
    paths = []
    monkeypatch.setattr(hub, "_get",
                        lambda path, retries=4: paths.append(path) or b"{}")
    monkeypatch.setattr(hub, "_PINS", {"OpenVoiceOS-Model-Exports/x-onnx": "cd" * 20})
    hub.repo_detail("OpenVoiceOS-Model-Exports/x-onnx")
    hub.raw_file("OpenVoiceOS-Model-Exports/x-onnx", "vocab.json")
    assert paths == [
        "/api/models/OpenVoiceOS-Model-Exports/x-onnx/revision/" + "cd" * 20 + "?blobs=true",
        "/OpenVoiceOS-Model-Exports/x-onnx/raw/" + "cd" * 20 + "/vocab.json"]


def test_cached_listing_matches_the_registry():
    cached = json.loads(REVISIONS_PATH.read_text(encoding="utf-8"))
    from_registry = {entry["hf_repo"]: entry["revision"]
                     for entry in HUB_ENTRIES.values()}
    assert cached == from_registry


def test_offline_check_passes_on_the_committed_registry():
    assert write.main(["--check", "--offline"]) == 0


def test_offline_check_fails_when_a_revision_is_missing(tmp_path, monkeypatch):
    index = tmp_path / "model_index"
    shutil.copytree(tables.INDEX_DIR, index)
    path = index / "translate.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[next(k for k, e in data.items() if "hf_repo" in e)]["revision"]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    monkeypatch.setattr(tables, "INDEX_DIR", index)
    assert write.main(["--check", "--offline"]) == 1


def test_sync_ignores_speech_repos_in_the_org(monkeypatch):
    org = "OpenVoiceOS-Model-Exports/"
    listing = [
        {"id": org + "stt_x_quartznet15x5_onnx",
         "tags": ["onnx", "automatic-speech-recognition"]},
        {"id": org + "opus-mt-xx-yy-onnx", "tags": ["onnx", "translation"]},
    ]
    monkeypatch.setattr(hub, "_get", lambda path, retries=4: json.dumps(listing).encode())
    fetched = []

    def detail(repo_id):
        fetched.append(repo_id)
        return {"sha": "ab" * 20, "siblings": [
            {"rfilename": name} for name in
            ("model.onnx", "config.json", "tokenizer.json")]}

    monkeypatch.setattr(hub, "repo_detail", detail)
    monkeypatch.setattr(card_parse, "classify", lambda files, config: None)
    _, lid, _, card_languages = write.build()
    assert fetched == [org + "opus-mt-xx-yy-onnx"]
    assert list(card_languages) == [org + "opus-mt-xx-yy-onnx"]
    assert lid == {}
