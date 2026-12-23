# Language tags
<!-- agent-hint
covers: how the router maps a BCP-47 tag onto a graph node: regions, scripts, fallbacks and malformed tags
source: linguonnx/translate/graph.py
generated: no
verify: python scripts/check_docs.py docs/language-tags.md && pytest -q test/test_docs.py
see: routing.md
note: install `.[test]` first, which has each extra that the examples need
-->

Nodes are BCP-47, and `normalize_tag` maps every shape onto one node name:
`por_Latn`, `POR` and `pt` all resolve to `pt`. A tag carrying a region the
models do not distinguish routes as its language, so `route("pt-BR", "en")`
serves `pt`.

A tag never loses its script. A region that implies another script resolves
to that script's node, so `zh-TW` and `zh-HK` route as `zh-Hant`, following
CLDR's likely subtags. With no such node the tag has no route: `az-Cyrl` and
`pa-PK` raise `NoRouteError` and do not route as `az` and `pa`.

A region a model does distinguish is a node of its own: `es-ES`, `es-419`,
`fr-CA` and `fa-AF` are served by MADLAD models. When such a node has no route
within the cap, because the cap leaves out the only model that serves it or
because no model reads it as a source, the router tries the language without
the region: first on the source side, then on the target side, then on both.
Under a 500 MB cap, `route("en", "es-ES")` serves `en -> es` through
`opus-mt-en-es-int8`. With `oversize_fallback=True` every one of these pairs
is tried within the cap before the cap is waived for any of them, and then
the pair whose largest model is smallest wins, the exact pair on a tie.

A region that is not a node goes to a region node of the same language when
CLDR language matching rates that node closer than the bare language. Mexico
and Argentina are in Latin America, so `es-MX` and `es-AR` route as `es-419`.
`es-GQ` is equally close to `es` and `es-ES`, so it routes as `es`. A bare `es`
keeps the generic Spanish route.

This fallback drops only a region, and only when the region does not change
the default script: `az-RU` is Cyrillic and `az` Latin, so `az-RU` never
routes as `az`. It never drops a script, variant or private-use subtag.
`available_languages` lists only the nodes the cap can reach, so a region node
the cap removes is left out of it, as `pt-BR` is.

A route says when its target is less specific than the request.
`Route.requested_tgt` holds the standard form of the requested target when
`Route.tgt` drops a region or a script of it, and `None` when the route
serves the target exactly.

`Route.requested_src` is the same for the source: it holds the standard form
of the requested source when `Route.src` drops a region or a script of it,
and `None` when the route reads the source exactly. `route("pt-PT", "en")`
gives `src` `pt` and `requested_src` `pt-PT`. A model or converter written for
the source variety, such as `sr-Latn`, gives `None`.

A target or source is exact when `linguatag.maximize` gives the same tag for
the request and for the node. `en` maximizes to `en-Latn-US`, so `en-US` on the
`en` node is exact and `en-GB` is not. `pt` maximizes to `pt-Latn-BR`, so
`pt-BR` on the `pt` node is exact.

`Route.regional_hint` names a model that writes the requested region but that
the size cap, a licence filter or the cache rule leaves out. It also names a
variety converter that only a missing extra keeps out: without
`linguonnx[rules]`, `route("en", "pt-PT")` gives `requested_tgt` `pt-PT` and
the hint `install linguonnx[rules] to add the desacordo-pt-PT converter to
pt-PT`. It is `""` when no such model exists.

`translate()` logs the dropped region once for each pair of requested target
and node, for each `Translator`. The level is WARNING when the hint names a
model, and DEBUG when the hint is empty. `route()` logs nothing.

```python
from linguonnx import load_translator

tx = load_translator()
r = tx.route("en", "es-CO")
print(r.tgt)            # 'es'
print(r.requested_tgt)  # 'es-CO'
print(r.regional_hint)
# 'madlad400-3b-mt-es_419-int8 (4945 MB) writes es-419, above
#  the 2048 MB size cap; pass max_model_mb=None'
```

With `max_model_mb=None`, the same request runs on
`madlad400-3b-mt-es_419-int8` and `r.tgt` is `es-419`. `r.requested_tgt`
stays `es-CO`, because no model writes Colombian Spanish, and
`r.regional_hint` is `""`. `route("en", "de-AT")` gives `requested_tgt`
`de-AT` and an empty hint.

When a bare language has no route, the router tries its default region. The
default region is where the language first appeared and is still spoken, as
`linguatag.with_default_region` gives it: `es` is `es-ES`, `pt` is `pt-PT` and
`en` is `en-GB`. The router tries it only when that node exists and keeps the
default script, and only when neither the bare pair nor any region-dropping
pair has a route, with or without the cap waived. A bare language that has a
route keeps it.

The router never changes the script of the output. Bare `yue` is Cantonese in
Simplified script (`yue-CN`), and the one Cantonese model writes Traditional
script, so `route("en", "yue")` has no route. Ask for `yue-Hant`.

Junk gets two different answers, because two callers with opposite needs share
the function. Building the graph is lenient: an exotic registry code that no
standard knows is lowercased, logged as a warning, and kept as a node, which
leaves the model routable instead of failing construction over one entry.
Caller input is strict: `route()`, `routes()` and `can_translate()` raise
`MalformedTagError` for a tag that cannot be parsed.

<!-- doc-check: norun one of the two lines is meant to raise -->
```python
tx.can_translate("en", "kea")   # False — well-formed, no runnable model
tx.route("en", "!!!")           # MalformedTagError, not NoRouteError
```

The distinction is the point. `NoRouteError` tells the caller their language is
not served, which is the wrong thing to go and fix when what actually arrived
was an unvalidated query parameter. A node the lenient path minted stays
addressable by the name it was given.

---
[← Prev](routing.md) · [Home](index.md) · [Next →](speed.md)
