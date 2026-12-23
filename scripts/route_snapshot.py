#!/usr/bin/env python3
"""Write or check the routing snapshot ``test/data/route_snapshot.tsv``.

One row per request and size mode: src, tgt, mode, hop count, then one
``src>tgt model target_token size_mb`` field per hop, or ``NoRouteError`` and
the first line of its message, then ``Route.requested_tgt`` (empty when the
route serves the target exactly). Only the registry is read; no model downloads.
The token column is what ``translate()`` passes; a template model such as
MADLAD shows None and writes its own ``<2xx>`` token.
The size budget variables are cleared, so the snapshot shows the library defaults.

    python scripts/route_snapshot.py          # rewrite the snapshot
    python scripts/route_snapshot.py --check  # exit 1 with a diff on change
"""
import argparse
import difflib
import os
import sys
from pathlib import Path

# linguonnx reads these at import time, so clear them before the import.
for _name in ("LINGUONNX_MAX_MODEL_MB", "LINGUONNX_MAX_DOWNLOAD_MB"):
    os.environ.pop(_name, None)

from linguonnx import load_translator
from linguonnx.limits import DEFAULT_MAX_MODEL_MB
from linguonnx.translate.graph import NoRouteError

SNAPSHOT = Path(__file__).resolve().parent.parent / "test" / "data" / "route_snapshot.tsv"
LEADERS = ["pt-PT", "pt-BR", "es-CO", "es-419", "fr-FR", "it-IT", "de-DE", "nl-NL",
           "da-DK", "kab", "hi-IN", "bn-IN", "mwr", "mwl", "ext-PT-x-barranco"]
HEADER = "src\ttgt\tmode\thops\troute\trequested_tgt"


def requests():
    pairs = []
    for lang in LEADERS:
        pairs += [(lang, "en"), ("en", lang)]
        if lang not in ("pt-PT", "pt"):
            pairs += [(lang, "pt"), ("pt", lang)]
    pairs += [("pt-PT", "pt-BR"), ("pt-BR", "pt-PT")]
    return sorted(set(pairs))


def row(translator, src, tgt, mode):
    kwargs = {} if mode == "default" else {"max_model_mb": None}
    try:
        route = translator.route(src, tgt, **kwargs)
    except NoRouteError as err:
        return [src, tgt, mode, "0", "NoRouteError: " + str(err).splitlines()[0], ""]
    # translate() asks for the last hop's token with the request's own tag.
    hops = [f"{h.src}>{h.tgt} {h.model_id} "
            f"{translator.target_token(h.model_id, tgt if h is route.hops[-1] else h.tgt)} "
            f"{h.size_mb}MB"
            for h in route.hops]
    return [src, tgt, mode, str(route.n_hops), " ; ".join(hops),
            route.requested_tgt or ""]


def build():
    # The library defaults, explicit: an import-time MAX_MODEL_MB must not leak in.
    translator = load_translator(max_model_mb=DEFAULT_MAX_MODEL_MB,
                                 oversize_fallback=True, count_cached_as_free=False)
    lines = ["\t".join(row(translator, s, t, m))
             for s, t in requests() for m in ("default", "unlimited")]
    return HEADER + "\n" + "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    if args.check:
        old = SNAPSHOT.read_text(encoding="utf-8")
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), "committed", "current"))
            return 1
        return 0
    SNAPSHOT.write_bytes(text.encode("utf-8"))
    print(f"{len(text.splitlines()) - 1} rows -> {SNAPSHOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
