"""Verify the committed registry against the cached revision listing."""

from __future__ import annotations

import json
import re
import sys
from typing import Dict, Iterable

from registry import tables


_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _hub_revisions(registries: Iterable[Dict[str, dict]]) -> Dict[str, str]:
    return {entry["hf_repo"]: entry["revision"]
            for registry in registries for entry in registry.values()
            if "hf_repo" in entry and "revision" in entry}


def check_offline() -> int:
    """Verify the committed registry against the cached revision listing."""
    registries = [json.loads((tables.INDEX_DIR / f"{kind}.json").read_text(
        encoding="utf-8")) for kind in ("translate", "lid")]
    hub = [(model_id, entry) for registry in registries
           for model_id, entry in registry.items() if "hf_repo" in entry]
    bad = [model_id for model_id, entry in hub
           if not _SHA_RE.fullmatch(entry.get("revision", ""))]
    for model_id in bad:
        print(f"  ! {model_id}: no 40-hex revision", file=sys.stderr)
    cached = json.loads(tables.REVISIONS_PATH.read_text(encoding="utf-8")) \
        if tables.REVISIONS_PATH.exists() else {}
    stale = cached != _hub_revisions(registries)
    if stale:
        print("hub_revisions.json: DRIFT - the cached listing differs from "
              "the registry", file=sys.stderr)
    print(f"hub entries: {len(hub)}, with revision: {len(hub) - len(bad)}")
    return 1 if bad or stale else 0
