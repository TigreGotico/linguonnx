"""HTTP access to the Hugging Face Hub."""

from __future__ import annotations

import http.client
import json
import time
from typing import Dict, List

from registry.tables import AUTHOR, HF_API, HF_RAW


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

#: Sent on every request. The Hub throttles hard on an unidentified agent.
USER_AGENT = "linguonnx-sync-registry/1.0 (+https://github.com/TigreGotico/linguonnx)"

HOST = "huggingface.co"

#: One kept-alive connection for the whole sync. A fresh TLS handshake per
#: request turns a 141-repo crawl into a twenty-minute one; reusing the socket
#: brings it under three. Reset to None on any error so the next call redials.
_CONNECTION = None


def _get(path: str, retries: int = 4) -> bytes:
    """GET an absolute path on the Hub, over a reused HTTPS connection."""
    global _CONNECTION
    last = None
    for attempt in range(retries):
        if attempt:
            time.sleep(2 ** attempt)  # back off; the Hub rate-limits bursts
        try:
            if _CONNECTION is None:
                _CONNECTION = http.client.HTTPSConnection(HOST, timeout=30)
            _CONNECTION.request("GET", path, headers={
                "User-Agent": USER_AGENT, "Accept": "*/*"})
            response = _CONNECTION.getresponse()
            body = response.read()
            if response.status == 404:
                raise FileNotFoundError(path)
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {path}")
            return body
        except FileNotFoundError:
            raise
        except Exception as err:
            # A half-consumed or reset socket cannot be reused.
            try:
                if _CONNECTION is not None:
                    _CONNECTION.close()
            finally:
                _CONNECTION = None
            last = err
    raise RuntimeError(f"GET {path} failed after {retries} tries: {last}")


def _get_json(path: str):
    return json.loads(_get(path))


#: The org also holds speech, TTS and G2P exports. Every text-translation and
#: language-identification repo carries one of these Hub tags; no other family does.
TEXT_MODEL_TAGS = frozenset(
    {"translation", "language-identification", "dialect-identification"})


def list_repos() -> List[dict]:
    """The org's translation and language-identification repos."""
    repos = _get_json(f"{HF_API}?author={AUTHOR}&limit=1000")
    return [repo for repo in repos if TEXT_MODEL_TAGS & set(repo.get("tags", ()))]


#: repo id -> commit sha to read it at. Filled by ``--check`` from the
#: committed registry, so a check compares against the commit each entry
#: pins and a later push to the repo is not drift.
_PINS: Dict[str, str] = {}


def repo_detail(repo_id: str) -> dict:
    pin = _PINS.get(repo_id)
    at = f"/revision/{pin}" if pin else ""
    return _get_json(f"{HF_API}/{repo_id}{at}?blobs=true")


def raw_file(repo_id: str, path: str) -> str:
    return _get(HF_RAW.format(repo=repo_id, rev=_PINS.get(repo_id, "main"),
                              path=path)).decode("utf-8")
