# Routing
<!-- agent-hint: how the router selects a route: prefer policies, hop caps, the size budget, pivot ranking, quality flags. Verify: `python scripts/check_docs.py docs/routing.md` and `pytest -q test/test_docs.py`. -->

No single translation model covers every pair anyone wants. Some pairs have a
dedicated bilingual model, some are only reachable inside a big multilingual
one, and some need two models chained through a third language. The routing
graph decides which, and hands the decision back to the caller.

Nothing in this document loads a model. Routing reads the registry, so you can
inspect coverage over thousands of pairs for the cost of parsing one JSON file.

## How a request picks a model

```python
from linguonnx import load_translator

tx = load_translator()
print(tx.route("en", "eu").model_ids)
# ('mt-hitz-en-eu-int8',)
print(tx.route("pt", "eu").model_ids)
# ('aina-translator-pt-ca-int8', 'mt-hitz-ca-eu-int8')
print(tx.route("pt", "ru").model_ids)
# ('m2m100-418M-int8',)
```

`en -> eu` has one model from HiTZ, the specialist for Basque. `pt -> eu` has
no direct model, so the router chains two models through Catalan. `pt -> ru`
has no direct bilingual model, so one multilingual model does the work.
The router picks among the candidate routes like this:

```mermaid
flowchart TD
    A["src, tgt"] --> B[Normalise the tags]
    B --> C{Region tag with no node?}
    C -- closer region node --> D["Route as that node, es-MX as es-419"]
    C -- no --> E[Keep the tag]
    D --> S[Keep models within the size limit]
    E --> S
    S --> F[Find every chain of at most max_hops models]
    F --> R{Route within the limit?}
    R -- yes --> H["Rank: flagged hops, hops or dedication, specialist, recency, licence, pivot, size"]
    R -- "no, region node" --> R2[Drop the region and search again within the limit]
    R2 --> R3{Route within the limit?}
    R3 -- yes --> H
    R3 -- no --> O[Oversize fallback: the smallest larger model]
    R -- "no, other tag" --> O
    O --> H
    H --> I[First route wins]
```

- **A specialist wins a tie.** At equal hop count and equal dedication, the
  institution that owns a language beats a model that only lists it. Only a
  measured specialist (the `OUTRANKS_DEDICATED` set, AI4Bharat) also beats a
  dedicated bilingual model. A generalist still wins when it is the better
  route by the earlier keys: `en -> et` picks `opus-mt-en-et-int8`, and
  `de -> gl` picks `m2m100-418M-int8`. See [Specialist
  provenance](#specialist-provenance).
- **A size limit applies to each model.** Routing prefers models of 2048 MB or
  less, and `max_model_mb` changes that number. See [Size budget](#size-budget).
- **A region tag goes to a closer region node.** `es-MX` resolves to the
  `es-419` node. When that node has no route within the limit, the router drops
  the region and serves `es`. See [Language tags](#language-tags).

```python
print(load_translator().route("en", "es-MX").model_ids)
# ('opus-mt-en-es-int8',)
tx = load_translator(max_model_mb=None)
print(tx.route("en", "es-MX").model_ids)
# ('madlad400-3b-mt-es_419-int8',)
```

Both graphs have the `es-419` node, and `es-MX` resolves to it in both. Its
only model is over 2048 MB. With the default limit, the router drops the
region and serves `en -> es` with `opus-mt-en-es-int8`. With the limit lifted,
`es-419` has a route. The router drops only the region, never the script.

## Capabilities, not edges

Nodes are BCP-47 language tags. An edge is a **capability**: a claim by one
model about what it can translate.

- A **bilingual** model (opus-mt / Marian) is one directed edge, `en -> pt`.
- A **multilingual** model (M2M100, NLLB, MADLAD) declares the set of
  languages it covers and is any-to-any inside it.
- A **directional** multilingual model covers a source set and a target set
  that differ, and cannot be run backwards. IndicTrans2 ships three of these:
  `en-indic` only goes English into 25 Indic tags, `indic-en` only the
  reverse, `indic-indic` is symmetric.

Storing the sets rather than the pairs is what makes this tractable. NLLB's 202
languages would be 40602 directed edges written out; the set is stored once and
expanded only when a pair is resolved. Directionality is stored too, because
treating a one-way model as any-to-any would let the router propose a hop that
fails at runtime.

## Coverage and runnability are separate

A capability says what a model's weights know. It also says whether this
library can **run** them, which is a different question. An entry can be a
correct claim about languages, and the model can still need packages that are
not installed. IndicTrans2 needs the IndicProcessor preprocessing chain from
the `indic` extra. The Proxecto Nós OpenNMT exports need Moses and subword-nmt
BPE from the `opennmt` extra.

The routing layer agrees with that. A model that cannot run is excluded from
`route()`, `routes()`, `can_translate()` and `available_languages`. A caller who
asks "will this work" before the call gets the same answer that `translate()`
gives:

```python
from linguonnx import load_translator

tx = load_translator()
print(tx.can_translate("en", "sat"))    # True — with the indic extra installed
```

Without the `indic` extra the answer is `False`. The pair is still covered by an
entry, and the `NoRouteError` message says so. It names the models that cover
the pair and the extra to install, for example
`indic-nlp-library-itt not installed; install linguonnx[indic]`. It does not
say that the language is unknown.

Runnability is registry data, not a list of architecture names in the router.
`scripts/sync_registry.py` writes `"runnable": false` and an
`"unrunnable_reason"` onto the entries of an architecture it knows has no
pipeline. When a pipeline lands, that flag stops being written and the models
route again with no change to `graph.py`. A caller building capabilities by
hand can state it directly with `Capability(runnable=False, ...)`; the default,
`None`, means "ask the registry".

One rule is applied on top of the flag, because it guards a failure with no
error at all: a Marian model that serves several targets from one decoder picks
its target with a `>>xxx<<` or `<2xx>` prefix token, and with no token it
answers in whichever of them it likes. An entry like that with no
`target_token` and no `target_token_template` is refused and logged rather than
routed.

A rule-based entry runs a Python function from an optional package. Its
`callable` field names the function, and the router checks that the module is
importable. The check uses the same `entry_runnability` function as the flag,
so a missing package excludes the entry in the same way. The reason names the
extra to install:

```
no route from 'pt' to 'ext-PT-x-barranco' within 2 hop(s) -- model(s) cover
this pair but cannot be run: pt2barranquenho (the 'pt2barranquenho' package is
not installed; install linguonnx[rules])
```

With the package installed, the entry routes like a dedicated bilingual model.
A route into Barranquenho from another language goes through Portuguese and
the `desacordo-pt-PT` word converter, because the rules read European
Portuguese. The `Route` shows the pivots and the licence of each hop:

```python
tx = load_translator()
route = tx.route("en", "ext-PT-x-barranco")
print(route.pivots)     # ('pt', 'pt-PT')
print(route.licenses)   # ('CC-BY-4.0', 'Apache-2.0', 'Apache-2.0')
```

## Routes

`tx.route(src, tgt)` returns a `Route`: an ordered list of `Hop`s, each naming
the model and the exact `(src, tgt)` it handles.

```python
from linguonnx import load_translator

tx = load_translator()
route = tx.route("pt", "eu")

print(route.n_hops)         # 2
print(route.model_ids)      # ('aina-translator-pt-ca-int8', 'mt-hitz-ca-eu-int8')
print(route.pivots)         # ('ca',)
print(route.licenses)       # ('Apache-2.0', 'Apache-2.0')
print(route.license_tier)   # 'permissive' — the worst tier on the chain
print(route.prefer)         # 'fewest_hops' — the policy that produced this
# 'phonological' or 'table'
print(route.pivot_basis)
print(route)
# [pt->eu, 2 hop(s), prefer=fewest_hops] pt->ca via aina-translator-pt-ca-int8 ...
#  | ca->eu via mt-hitz-ca-eu-int8 (dedicated, Apache-2.0, specialist:HiTZ)
```

A `Route` is always available to the caller, and `translate(...,
return_route=True)` hands it back alongside the text. That is the point: a
pivot through a third language changes the quality of the output, so it must
never happen silently.

## Cost ordering

Every candidate route is scored by a tuple, lowest first. The policy reorders
the hop terms; it does not run a different search.

| `prefer=` | key |
|---|---|
| `"fewest_hops"` (default) | `(flagged_hops, hops, unproven_hops, multilingual_hops, non_specialist_hops, recency, licence_tier, pivot_rank, size, model_ids)` |
| `"dedicated"` | `(flagged_hops, multilingual_hops, hops, non_specialist_hops, recency, licence_tier, pivot_rank, size, model_ids)` |

Read in order, that means:

1. **Hop count or dedication**, depending on the policy.
   Under `fewest_hops`, a hop served by a specialist in `OUTRANKS_DEDICATED`
   comes next: see "A measured specialist outranks a dedicated model" below.
2. **A dedicated bilingual model beats a multilingual one for the same pair.**
   `en -> pt` picks `opus-mt-en-pt` over M2M100, under both policies.
3. **Specialist provenance**: the institution that owns the language beats a
   generalist that merely covers it. See "Specialist provenance" below.
4. **Recency**: the more recently published upstream model, as a last resort.
5. **Licence tier**: permissive before share-alike before non-commercial.
6. **Pivot preference**: a linguistically closer pivot before a further one.
7. **Smaller model**, then model id, so the ranking is deterministic and the
   same registry always produces the same answer.

**The hop-count-versus-dedication tradeoff is unmeasured for this model set.**
Whether two strong Marian hops (`pt -> en -> ru`) beat one MADLAD or M2M100 hop
(`pt -> ru`) is genuinely pair-dependent, and settling it needs a benchmark
rather than intuition. So it is a parameter, not a baked-in assumption:

```python
tx = load_translator(prefer="fewest_hops")   # the default
tx = load_translator(prefer="dedicated")     # 2 dedicated hops > 1 multilingual
# or per call
print(tx.route("pt", "ru", prefer="fewest_hops").model_ids)
```

`fewest_hops` is the default because it is the conservative choice: it never
doubles latency or compounds error unless it is asked to. It is not a claim
that it produces better text.

The two policies give different routes. Under the default, `pt -> ru` is one
M2M100 hop. Under `prefer="dedicated"` it is a chain of two Marian models
through English.

```python
tx = load_translator()
print(tx.route("pt", "ru").model_ids)
# ('m2m100-418M-int8',)
print(tx.route("pt", "ru", prefer="dedicated").model_ids)
# ('opus-mt-pt-en-int8', 'opus-mt-en-ru-int8')
```

Basque is a good illustration of why the default graph is not flat: **M2M100
does not support Basque at all**, `eu` is absent from its 100 codes. Leaving
Basque to a general multilingual model would have dropped it entirely, so the
dedicated `opus-mt-*-eu` and `mt-hitz-*-eu` models are what make it reachable
under `prefer="dedicated"`, and MADLAD is what makes it a single hop by
default.

## Specialist provenance

Being *covered* by a model and being *owned* by an institution that studies
the language are different facts, and the plain cost-ordering tiers above
cannot see the difference: "dedicated beats multilingual" only asks whether a
model *is* the pair, not who built it or how well. A big multilingual model
that lists Basque as one of a hundred codes is, in that sense, on equal
footing with HiTZ - the institute whose entire remit is Basque - the moment
both happen to be dedicated (or both multilingual) for the same pair.

`SPECIALIST_MAP` in `linguonnx/translate/graph.py` names, for a handful of
languages, the institution that is *the* specialist for it:

| Language(s) | Institution |
|---|---|
| Basque (`eu`) | HiTZ |
| Galician (`gl`), Asturian (`ast`) | Proxecto Nós |
| Catalan (`ca`), Aragonese (`an`), Occitan/Aranese (`oc`) | Projecte AINA |
| Indic block (`hi`, `bn`, `ta`, `te`, `ml`, `mr`, `gu`, `pa`, `ur`, `sa`, and the rest of the IndicTrans2 set) | AI4Bharat |
| West-African pairs (`bam`, `bbj`, `fon`, `ewe`, `mos`) | Masakhane |
| Estonian and Finno-Ugric minority languages (`et`, `vro`, `sma`) | TartuNLP |
| Livonian (`liv`) | liv4ever |

A model's registry entry carries `provenance_org` when it is a fine-tune or
export from one of these institutions (see `PROVENANCE_BY_PREFIX` in
`scripts/sync_registry.py`, derived from the model_id prefix, not guessed
from the card). `TranslationGraph` checks that against `SPECIALIST_MAP` for
the specific `src`/`tgt` being routed - `is_specialist_for(org, src, tgt)` -
so a specialist institution's own model into some third pivot language does
not count as "specialist" for that leg; only its claim on the language(s) the
table names does.

This is a **default policy, not a wall** - consistent with the rest of this
module's design (see "Choosing the path yourself" below). For a specialist
that is not in `OUTRANKS_DEDICATED`, it only breaks a tie between routes that
already tied on hop count and dedicated-vs-multilingual status. A generalist still wins, and is still used, whenever no
specialist model covers the pair at all - Basque is served by MADLAD or
M2M100 just fine when no HiTZ model is in the graph. And a hand-built `Route`
passed to `translate(route=...)` or resolved from an explicit `models=[...]`
runs exactly as given: nothing here second-guesses a caller who already knows
which model they want. The ranking is inspectable, not just applied: every
`Hop` carries `.specialist`, `.provenance_org`, and `.release_date`, and
`Route.specialist_hops` / `Route.n_non_specialist_hops` summarise them, so a
caller can see *why* a route won without re-deriving it from the registry.

### A measured specialist outranks a dedicated model

`OUTRANKS_DEDICATED` in `linguonnx/translate/graph.py` names the specialists
whose multilingual model scores better than the dedicated bilingual model for
their languages. Under `fewest_hops`, a route through such a specialist beats
a route with the same hop count through a dedicated model. Under `dedicated`,
the dedicated model still wins.

The set holds AI4Bharat. On the first 100 rows of NTREX-128, chrF. "Other model" is the
model that IndicTrans2 is compared with.

| Pair | Other model | Its chrF | IndicTrans2 dist-200M |
|---|---|---:|---:|
| `en -> hi` | opus-mt | 28.0 | 44.8 |
| `hi -> en` | opus-mt | 39.8 | 57.1 |
| `en -> ur` | opus-mt | 26.3 | 51.5 |
| `ur -> en` | opus-mt | 31.5 | 62.6 |
| `en -> mr` | opus-mt | 10.3 | 50.9 |
| `mr -> en` | opus-mt | 18.1 | 64.1 |
| `en -> ml` | opus-mt | 29.9 | 50.3 |
| `ml -> en` | opus-mt | 31.7 | 60.2 |
| `bn -> en` | opus-mt | 44.2 | 53.8 |
| `pa -> en` | opus-mt | 29.0 | 65.8 |
| `en -> gu` | m2m100-418M | 7.2 | 48.4 |
| `gu -> en` | m2m100-418M | 10.3 | 61.7 |
| `en -> kn` | m2m100-418M | 13.7 | 46.3 |
| `kn -> en` | m2m100-418M | 9.9 | 58.1 |
| `en -> ta` | m2m100-418M | 20.9 | 53.4 |
| `ta -> en` | m2m100-418M | 30.9 | 55.9 |

TartuNLP is not in the set. Its smugri model scores lower than opus-mt for
Estonian: `en -> et` 43.0 against 49.5, and `et -> en` 47.3 against 56.0. A
specialist enters the set only with a measurement like this one.

### The rule behind the table, not just the table

Two languages in the table are shipped by **two** of these institutions, and
which one wins looks arbitrary until you read it as one rule, not two special
cases:

> **Ties between specialist institutions break on the geographical proximity
> of the institution to the language.**

- **`ast` (Asturian) -> Proxecto Nós, not Projecte AINA.** Both institutions
  publish an `es -> ast` model. Asturian sits on the Galician-Portuguese
  continuum - Eonavian (Galician-Asturian) is spoken across the Navia-Eo
  border strip between Asturias and Galicia - so the Galician institute is
  the geographically adjacent one, and it wins.
- **`an` (Aragonese) -> Projecte AINA, not Proxecto Nós.** Both institutions
  ship an `es -> an` model too (`aina-translator-es-an`, `nos-mt-es-arg`).
  Aragonese borders Catalonia and shares the Aragon-Catalan transitional
  dialect zone (the *Franja Oriental*), so the Catalan institute is the
  adjacent one here instead, and it wins.

Without this written down, a future maintainer who notices "Nós ships an
Aragonese model and it's losing to AINA" - or the mirror image for Asturian -
will read it as a routing bug and "fix" it into an inconsistency: whichever
institution ships a pair should just win, symmetrically. It is deliberately
*not* symmetric. Proximity is the rule; `eu -> HiTZ`, the Indic block ->
AI4Bharat, and the rest of the table are the unambiguous cases where only one
institution is geographically anywhere near the language at all. `ast` and
`an` are where the rule actually has to do work, which is exactly why they
are the two entries worth writing a rule down for.

### Recency: a last resort, and only ever upstream

Below specialist provenance sits one more tie-break: the more recently
published model wins, consulted only once hop count, dedication, and
specialist provenance have all already tied.

"Recently published" means the **upstream** model's own creation date -
`Capability.release_date`, sourced by hand from each institution's *source*
repository on the Hub (`HiTZ/mt-hitz-es-eu`, `projecte-aina/...`,
`ai4bharat/...`, and so on), never this project's own `Linguonnx` mirror.
That distinction matters because it is a trap otherwise: every mirror this
project exports gets a fresh `lastModified` the day it is exported, so if the
mirror's own timestamp were used, re-uploading *any* model - fixing a
licence tag, adding an int8 variant, nothing to do with quality - would
silently promote it over everything else on recency alone. The registry
field is deliberately populated from the upstream repo's `createdAt`, once,
by hand, and the sync script documents exactly where each date came from
(`PROVENANCE_BY_PREFIX` in `scripts/registry/tables.py`).

Some dates are not verified: Proxecto Nós's `proxectonos` org repos and
TartuNLP's `smugri` model have no date, rather than a guessed one. An undated
model sorts as if it were infinitely old. It never wins a recency comparison,
and it never blocks a route for a reason it has no evidence for. It stops
competing on this one tier, and the router compares licence and size next.

## Hop cap

```python
tx = load_translator(max_hops=2)             # the default
# a per-call override
print(tx.route("pt", "en", max_hops=1))
```

`max_hops=1` means direct models only: it raises `NoRouteError` rather than
pivoting, which is the strict mode for when quality matters more than coverage.
`max_hops=2` is the default. Anything higher is allowed but not recommended —
translation error compounds multiplicatively per hop while latency only adds
up, so a third hop costs a lot and buys little. It is not forbidden, because
the caller may know something the registry does not.

The word converter for European Portuguese is outside this count. A `pt-PT`
request gets the best route to `pt` under `max_hops`, then the converter hop,
so `route("en", "pt-PT", max_hops=1)` has two hops. See
[translate.md](translate.md#marian-group-models).

`max_hops` must be at least 1, and the per-call override is held to the same
rule as the constructor: `route(src, tgt, max_hops=0)` raises `ValueError`. A
route with no hops translates nothing, so there is no reading of `0` worth
guessing at.

## Size budget

`max_model_mb` is the largest single model routing may put on a route. A model
over the budget is left out, and the router looks for a chain of smaller ones
instead of failing.

With no budget set, routing prefers models of 2048 MB or less
(`linguonnx.limits.DEFAULT_MAX_MODEL_MB`). M2M100-418M and the aina models fit
under that, and MADLAD does not. A pair that nothing under 2048 MB can serve
falls back to the smallest larger model that covers it, so each language stays
routable: 591 on a base install, and 606 with every extra. `en -> tyv` goes to MADLAD and `pt -> ru` stays on M2M100.

A budget that you set is a filter. It comes from `max_model_mb=` or from
`LINGUONNX_MAX_MODEL_MB`, and no route goes past it unless you also pass
`oversize_fallback=True`. A `LINGUONNX_MAX_DOWNLOAD_MB` below 2048 lowers the
default, and the fallback stops at that same number.

<!-- doc-check: norun the second line's answer depends on the local cache -->
```python
tx = load_translator(max_model_mb=500)
print(tx.route("pt", "ru").model_ids)
# ('opus-mt-pt-en-int8', 'opus-mt-en-ru-int8')
```

Without the budget that pair is one hop through `m2m100-418M-int8`, 1207 MB.
With it, two Marian models of 172 MB and 169 MB do the same work through
English: 341 MB fetched instead of 1207 MB, at two encoder-decoder passes
instead of one. That is the trade the budget exists to make, and it is the
reason the budget does not simply refuse the pair.

The budget is per **model**, not per route. Six 100 MB hops pass a 500 MB
budget; one 600 MB model does not. The number bounds what a single fetch can
cost, which is the thing that fails on a slow link.

### Download cost, not memory cost

By default `count_cached_as_free=True`, and a model already in
`~/.cache/linguonnx` passes the budget however big it is. Nothing is
downloaded to find that out — the cache directory is inspected, the hub is
never contacted.

The two settings answer two different questions:

| | reading | set |
|---|---|---|
| `count_cached_as_free=True` (default) | "do not **download** more than this" | metered or slow connection |
| `count_cached_as_free=False` | "do not **use** a model bigger than this" | small disk, or a memory ceiling |

So `prefetch("madlad400-3b-mt-int8", kind="translate")` at startup keeps MADLAD
routable under a 500 MB budget: the download it was excluded for has already
been paid. Under `count_cached_as_free=False` it stays excluded, because there
the number is about the model, not the fetch.

The default is `True` because the budget is a *download* budget: refusing a
model already on disk costs quality and saves nothing.

### What a budget costs in coverage

Over the default selection (int8 and rule-based models that are not
non-commercial, 206 models), with an empty cache. The figure is for a base
install. The table also gives the languages with every extra installed:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/budgets-dark.svg">
  <img alt="On a base install, a 500 MB budget keeps 133 of 206 models but only 234 of 591 languages; 300 MB keeps 77 languages." src="img/budgets.svg">
</picture>

`img/plot_budgets.py` makes this figure from `benchmarks/results.json`, which `scripts/benchmark.py` writes.

| `max_model_mb` | models kept | languages, base install | languages, every extra |
|---|---|---|---|
| none | 206 | 591 | 606 |
| 2000 | 187 | 288 | 303 |
| 1000 | 159 | 237 | 258 |
| 500 | 133 | 234 | 255 |
| 300 | 122 | 77 | 79 |

The model column and the language column tell different stories, and the second
one is the one to plan against. A 500 MB budget drops 73 of 206 models, but
those 73 include `madlad400-3b-mt-int8` (4945 MB), `m2m100-1.2B-int8` (2344 MB)
and `m2m100-418M-int8` (1207 MB), and the big multilingual models are where the
long tail of languages lives. MADLAD is the only model in the registry with
Tuvan at all; no chain of small models replaces it, because there is no small
model on either side of it.

What survives is what has bilingual models: the 234 languages (255 with every
extra) that opus-mt, mt-hitz, NLLB-200-distilled and the Iberian pairs cover
between them.
`pt -> ru`, `nl -> fi`, `pt -> eu` all still route under 500 MB, as chains.
`en -> tyv` does not, because MADLAD is the only model with Tuvan.

So a budget is not a way to shrink the registry evenly. It keeps the
well-served pairs and drops the tail, and `available_languages` says which is
which:

```python
tx = load_translator(max_model_mb=500, count_cached_as_free=False)
print(len(tx.available_languages))       # 255 — with every extra, 234 on a base install
print(tx.can_translate("pt", "ru"))      # True — via a chain
print(tx.can_translate("en", "tyv"))     # False — only MADLAD has Tuvan
```

`available_languages` is filtered by the budget for the same reason it is
filtered by runnability: a caller reads it as "these are the languages I can
ask for", and it has to answer for the models `route()` will actually use.

### Keeping the tail anyway: `oversize_fallback`

The table above is the reason a budget set for *latency* is a bad instrument.
On a warm server nothing is being downloaded; the cost the budget is really
bounding is ONNX session-load time, which a 1.8 GB model pays on every request
that a 4-slot model cache cannot keep warm. But the budget that fixes that
deletes 400 languages, because the tail exists only inside the models it
excludes.

`oversize_fallback=True` makes a budget you set a **preference** instead of a
filter. It is the default only for the library's own budget:

<!-- doc-check: norun the answers depend on the registry and the local cache -->
```python
tx = load_translator(max_model_mb=500, oversize_fallback=True)

print(tx.route("en", "ca").model_ids)      # ('opus-mt-en-ca-int8',)   157 MB
print(tx.route("en", "tyv").model_ids)     # ('madlad400-3b-mt-int8',) 4945 MB
print(tx.route("en", "tyv").waived_size_cap)  # 500
print(len(tx.available_languages))         # 606 with every extra (591 on a base install), not 255
```

`en -> ca` stays on the small model, because one exists. Tuvan routes at
all, because nothing under the cap has it and the alternative is not a
different route but no route. Four rules make that safe:

- **Per request.** The wider search runs only for the pair that came back
  empty. A pair with a route under the cap never enumerates an oversized
  model, so an oversized model can never *win* a pair a small one serves.
- **Smallest sufficient.** The cap is raised one model size at a time, not
  lifted. A pair in both NLLB (1866 MB) and MADLAD (4945 MB) gets NLLB.
- **Per model, not per route.** A two-hop chain of 237 MB models is 474 MB in
  total and is found by the capped search. The cap bounds one session load,
  and a chain pays it in pieces the cache can hold.
- **Never past the download budget.** The escalation stops at
  `LINGUONNX_MAX_DOWNLOAD_MB` (8192 MB by default), so routing keeps agreeing
  with what `ensure_model_files` will fetch — except for a model already on
  disk, which `ensure_model_files` does not budget-check either, because it
  downloads nothing. Routing keeps such a model as a fallback step for the
  same reason.

`Route.waived_size_cap` says which cap a route was allowed past, and `None`
says the route fits the budget. `str(route)` reports it too. An exception to a
limit an operator configured must be visible, or it is indistinguishable from
the limit not working.

With `oversize_fallback=True`, `count_cached_as_free` defaults to `False`. The
cached-is-free exemption is right for a download budget and wrong here: on a
warm cache it exempts every model there is, and the budget silently stops
doing anything.

That default belongs to the **constructor flag only**. Passing
`oversize_fallback=True` to a single `route()` call on a graph built without it
keeps that graph's `count_cached_as_free`, which is `True`, so on a warm cache
the cap already exempts every cached model and the per-call flag has almost
nothing left to do — and `waived_size_cap` stays `None`, because no cap was
waived: the model was admitted by the cached-is-free rule, not by the fallback.
Pass `count_cached_as_free=False` in the same call to get the constructor's
load-latency semantics per request:

<!-- doc-check: norun the answer depends on what this host has cached -->
```python
tx.route("en", "tyv", oversize_fallback=True, count_cached_as_free=False)
```

### The budget and the hop cap interact

A budget can make a one-hop route impossible where one existed, and the chain
that replaces it needs a hop. Both caps came from the caller, so neither is
raised on the caller's behalf — `NoRouteError` names the one that bound
instead:

```
no route from 'pt' to 'ru' within 1 hop(s) (max_hops=1: only direct models
were considered); a 2-hop route exists, so raise max_hops to use it -- the 500
MB size cap (max_model_mb) excluded the model(s) that would serve this:
m2m100-418M-int8 (1207 MB). Raise the cap, allow more hops so smaller models
can be chained, or prefetch the model so the download is already paid for
```

Both constraints are reported when both are true. When neither is — when the
pair is simply not covered — the budget is not mentioned at all, and the
licence and runnability hints say what covers the pair elsewhere.

### Per call, and from the environment

`max_model_mb` and `count_cached_as_free` override per call, the way `max_hops`
and `prefer` do. Omitting a keyword inherits the translator's value; passing
`max_model_mb=None` lifts the budget for that one call, because `None` already
means "no budget" and cannot also mean "inherit".

<!-- doc-check: norun the answers depend on what this host has cached -->
```python
tx = load_translator(max_model_mb=500)
tx.route("pt", "ru")                        # inherits the 500 MB budget
tx.route("pt", "ru", max_model_mb=2000)     # this call only
tx.route("pt", "ru", max_model_mb=None)     # no budget for this call
tx.route("pt", "ru", count_cached_as_free=False)
```

`LINGUONNX_MAX_MODEL_MB` sets the default, alongside the other bounds in
`linguonnx/limits.py`, so an operator can impose it on a deployment without
patching the caller. An explicit `max_model_mb=` argument, including
`max_model_mb=None`, overrules it.

When neither is set, the default is not "no budget": it is the cold-download
bound, `LINGUONNX_MAX_DOWNLOAD_MB` (8192 MB). Routing has to agree with what
the download path will actually fetch. Without that, `precision="fp32"` let
the router plan a hop through the 19.7 GB `madlad400-3b-mt`, `can_translate`
answered `True` for the 270 languages only MADLAD serves, and `translate`
then raised `DownloadTooLargeError`. Raise `LINGUONNX_MAX_DOWNLOAD_MB`, or
pass `max_model_mb=None`, to route over the big fp32 exports deliberately.

Routing is the only thing the budget governs. `translate(model=...)` pins a
model and bypasses routing entirely, and it stays pinned; the download bound
that protects that path is `LINGUONNX_MAX_DOWNLOAD_MB`, in
`linguonnx/model_manager.py`.

### Routing is cache-dependent

Whenever `LINGUONNX_MAX_DOWNLOAD_MB` is below the largest runnable model, the
same registry and the same configuration can give two hosts different routes.
`ensure_model_files` checks the download budget only when a file is missing, so
a model already on disk costs no download and the budget never sees it. Routing
follows that rule, because the alternative is to promise a route the downloader
then refuses.

With a 600 MB budget:

| box | `tx.route("en", "tyv")` |
|-----|-------------------------|
| cold | `NoRouteError` |
| warm (MADLAD on disk) | `('madlad400-3b-mt-int8',)` |

Both answers are correct for the box they came from. The cold box is telling
the truth: it cannot fetch 4945 MB under a 600 MB budget. The warm box is also
telling the truth: it has to fetch nothing.

Two consequences worth planning for.

- A fleet is not uniform unless its caches are. Prefetch the models you intend
  to serve, or raise the budget above the largest one, and the difference goes
  away. Either way, do not read one box's `languages` as the fleet's.
- The first response for a language in this tail is slow, because the cost is
  session-load time on multi-gigabyte weights, not download time.

The exemption is per model, not per size. A cached 4945 MB model does not admit
an uncached 1207 MB one alongside it: the escalated search re-checks the budget
against each model, so nothing enters a route that the download path would
reject.

The coverage figures in this document are not cache-dependent. They are pinned
in `test/test_translate_registry_numbers.py` under
`count_cached_as_free=False` with the budget cleared, which is what makes them
a property of the registry rather than of a machine.

### What a route costs to fetch

A `Route` reports the download it implies, so a caller choosing between routes
can see it rather than infer it from `size_mb`:

<!-- doc-check: norun the split depends on what this host has cached -->
```python
for route in tx.routes("pt", "ru")[:3]:
    print(route.model_ids, route.download_size_mb, route.cached_size_mb)
# ('m2m100-418M-int8',)                        1207   0
# ('opus-mt-pt-en-int8', 'opus-mt-en-ru-int8')    0 341
```

`download_size_mb` is what is missing, `cached_size_mb` is what is already on
disk, and `models_size_mb` is their sum. All three count each **model** once,
so a route that uses one multilingual model for two hops counts it once —
unlike `total_size_mb`, which is a per-hop sum because it is a cost proxy in
the route ranking, where a model used twice is used twice.

Fetch cost does not enter the ranking. It changes with the cache, and a
translator that reordered its routes as models were downloaded would give two
hosts in one fleet different answers with nothing to explain it. The number is
reported so the caller can decide; it is not decided for them.

## Fetching on the request path

Downloading an absent model while a caller waits is a trade, not a fact, so it
is a setting: `fetch_on_demand`.

`True`, the default, is the long-standing behaviour — the first request for an
uncached pair pays the download, and the whole registry stays reachable. That
is right on a well-provisioned server, and it is why the default did not
change: a deployment that upgrades must not silently lose coverage.

`False` is the embedded, metered-link, small-disk stance. Routing is built over
the models that are already cached, so:

- a pair a **cached chain** covers is still served by that chain, even when the
  direct model for it is absent — falling back to a cached route beats an
  error;
- a pair **nothing cached** covers raises `NoRouteError`, and the message says
  the model is not cached and names it, so the fix is a prefetch rather than a
  guess about an unsupported language.

<!-- doc-check: norun the answer depends on what this host has cached -->
```python
tx = load_translator(fetch_on_demand=False)
tx.route("en", "eu")
# NoRouteError: no route from 'en' to 'eu' within 2 hop(s) -- model(s) cover
# this pair but are not cached and fetch_on_demand is off: mt-hitz-en-eu-int8
# (90 MB); prefetch them (linguonnx.model_manager.prefetch) or pass
# fetch_on_demand=True to download on the request path
```

It composes with the size budget rather than duplicating it. `max_model_mb`
bounds a model's **size**; `fetch_on_demand` bounds its **presence**. With
`fetch_on_demand=False` an absent model is unavailable however small it is, and
`count_cached_as_free` stops mattering for it, because every model left in the
graph is cached. `LINGUONNX_MAX_DOWNLOAD_MB` is the last line of the same
defence — under `fetch_on_demand=False` there is nothing left for it to refuse,
because no download is attempted on the request path at all.

The cache is read when the `Translator` is built, not per request: a model
prefetched into a running server is picked up on the next build, so a prefetch
and a restart go together.

## Measured quality

The registry's old parity numbers — the ones on some model cards claiming
int8 matched fp32 40%, 70%, 90% of the time — came from 5 to 20 hand-written
sentences scored by exact string match. That sample size cannot be trusted:
re-measuring `opus-mt-az-en` beam-4 on the same handful of sentences read
40%, then 100%, then, on 100 real [FLORES-200](https://github.com/facebookresearch/flores)
devtest sentences, **14%**. Exact match also scores a synonym swap or a
reworded clause as a total failure, so it cannot tell "int8 broke this" apart
from "these two outputs are both fine and merely phrased differently."

A model's `quality` field, when present, replaces that with something a
number actually means something for:

- **Corpus**: FLORES-200 devtest, the same 100 sentences for every model that
  shares a source language, so scores are comparable across models. Where a
  language is not in FLORES-200 at all — Ghomala' and Mossi are not — the
  corpus field says which one was used instead (`mafand-test`). **Read it
  before comparing two scores.** chrF is not calibrated across corpora, and
  neither the absolute floor below nor `min_chrf=` looks at this field: both
  compare `chrf_vs_ref` as a bare number. The field is what lets a human tell
  them apart, and what the flag message quotes; it is not an automatic guard.
  See `linguonnx/translate/quality.py`, "Corpora are not interchangeable".
- **Metric**: [chrF](https://github.com/mjpost/sacrebleu), scored against the
  **human FLORES reference**, not against the other precision's output. A
  precision-vs-precision "agreement" score alone is a trap: the Azerbaijani
  opus-mt trio agreed with themselves only 61-78 chrF between int8 and fp32,
  which looks alarming, until you score each precision against the actual
  reference and find them within 0.6 chrF of *each other* — both equally
  wrong, not one broken relative to the other. Agreement chrF is kept as a
  secondary number (`chrf_vs_fp32`) precisely because it is not, by itself,
  a quality signal — see `linguonnx/translate/quality.py` for the full
  reasoning.
- **Sample size**: always reported next to the score (`n`), because a score
  with no visible sample size next to it is exactly the failure mode above.

```python
from linguonnx.model_manager import list_models

registry = list_models(kind="translate")
print(registry["opus-mt-en-es"]["quality"])
# {'corpus': 'flores200-devtest', 'metric': 'chrf', 'mode': 'greedy',
#  'n': 100, 'chrf_vs_ref': 54.9}
```

**Absence is not zero.** Most entries have no `quality` key at all — this
project has not measured them yet, and an unmeasured model is not the same
thing as a bad one. Nothing here invents a number for an unmeasured entry;
routing, ranking, and the filters below all treat "not measured" and "scored
badly" as distinct states.

### Flags

Two independent checks, either one enough on its own — see
`linguonnx.translate.quality.quality_flag_reasons` for the exact logic:

- **Absolute floor**: chrF-vs-reference below 40 flags the entry. An entry
  with no score of its own takes the score of its other precision, so
  `opus-mt-az-en-int8` carries the flag that `opus-mt-az-en` measured. An
  entry with its own score is judged on that score. This is what should have
  caught the Azerbaijani `opus-mt-*-az`/`opus-mt-az-*` trio and
  `m2m100_418M_en_hau_rel_news_ft` from the start — both hallucinate proper
  nouns and repeat garbled phrases on real news-domain text, in *both*
  precisions, which is a base-model/domain-mismatch problem independent of
  quantisation. Their `notes` say so explicitly; look there for the
  qualitative detail this field does not carry.

  `m2m100_418M_bbj_fr_rel_news_ft` and `m2m100_418M_mos_fr_rel_news_ft` are
  flagged for the same reason, measured on MAFAND-MT test rather than
  FLORES-200: chrF 26.1/25.5 and 23.7/23.9 (fp32/int8), with 3 to 8 of the
  100 in-domain outputs ending in a repeated multi-word phrase, and far more
  than that on out-of-domain input. Two things were ruled out before the
  finding was recorded as upstream. It is not the `__sw__` token these
  fine-tunes reuse for their real language: in-domain text translates into
  correct French through it, and `load_detector()` reads the output as `fr`.
  It is not our decode loop either: upstream `transformers` fp32 loops on the
  same inputs at the same settings — beam 4, `max_new_tokens=128`,
  `length_penalty=1.0`, `early_stopping=False`, all four recorded in the
  `quality` block so the score can be reproduced from the repo. (These models'
  own `generation_config.json` says 512; linguonnx's default is 128, and a cap
  that truncates long output moves chrF, so `mode` alone would not have pinned
  the number down.) `no_repeat_ngram_size=3` breaks every loop observed, and
  is left off by default on purpose — see below.
  A low score alone keeps a model in the registry, where it loses in ranking.
  A model leaves only with evidence that it does not translate or answers in
  the wrong language, and only when another model serves the pair.
  `opus-mt-en-jap` left on that evidence: chrF **6.1** on 100 FLORES-200
  devtest sentences, with every output in the register of its scripture
  training corpus. `"I live in Lisbon."` came back as
  `わたし は 争い に よ っ て 生き る `, where M2M100-418M gives
  `私はリスボンに住んでいます。`. `skipped.json` records the withdrawal, so a
  registry sync does not add the model back.

- **int8 gap**: int8 trailing fp32 by more than 2 chrF (against the
  reference) flags the int8 entry. Every pair actually measured — weak and
  strong alike — showed int8 within about 0.6 chrF of fp32, so 2.0 leaves
  headroom before flagging while still catching a real regression if one
  ever turns up.

A flag ranks a model last under every routing policy. A flagged model serves
a pair only when nothing else does, so two clean hops beat one flagged hop.
`Route.n_flagged_hops` and `str(hop)` show when a flagged model ran.
`exclude_flagged=True` removes flagged models from the graph:

```python
from linguonnx.translate.quality import is_quality_flagged

print(is_quality_flagged("opus-mt-az-en"))    # True — below the absolute floor
print(is_quality_flagged("opus-mt-en-es"))    # False — a calibration-set model
```

### Filtering on it

`load_translator` takes the same two knobs `precision=`/`max_model_mb=`
already established — the field informs, and the caller decides:

```python
from linguonnx import load_translator

# Fall back to fp32 wherever int8 alone is flagged, instead of losing the
# pair: precision=None keeps both precisions in play, exclude_flagged=True
# drops whichever entries were actually flagged (which may be one precision
# of a pair, both, or neither).
tx = load_translator(precision=None, exclude_flagged=True)

# Or set a hard floor directly. A model with no measurement passes through
# untouched - it was never checked against this number.
tx = load_translator(precision=None, min_chrf=50.0)
```

An explicit `models=[...]` still overrides every filter, quality included —
naming a model is asking for exactly that model, flagged or not:

```python
tx = load_translator(models=["opus-mt-az-en"], exclude_flagged=True)
print(tx.route("az", "en").model_ids)
# ('opus-mt-az-en',)
```

`Translator.quality_flag_reasons(model_id)` explains a specific flag, looking
the id up against the full registry rather than just the models a particular
`Translator` was built with — an int8 entry's gap check needs its fp32
counterpart's number even when that counterpart was filtered out of the
graph the `Translator` is actually routing over:

```python
tx = load_translator(precision="int8")
for reason in tx.quality_flag_reasons("opus-mt-az-en"):
    print(reason)
# chrF-vs-reference 25.9 is below the 40 floor (flores200-devtest, n=20)
```

## Routable is not usable

Everything above is whole-model: one chrF number per entry. A model can also
advertise one language and answer in another, which no single number can say.

`madlad400-3b-mt` covers Chuvash. Ask it for `en -> cv` and it returns
Russian — `"Good day, my friend."` comes back as `"Добрый день, мой друг."`.
The routing is correct: `<2cv>` is SentencePiece piece 222, distinct from
`<2ru>`'s 118. The model is asked for Chuvash and writes Russian. MADLAD is
the only model in the registry with Chuvash at all, so `cv` is counted as
routable and is not usable.

So an entry may carry `language_flags`, one language at a time, with the
observation behind it:

```json
"language_flags": {
  "cv": {"reason": "answers in ru",
         "evidence": "en→cv 'Good day, my friend.' → 'Добрый день, мой друг.'",
         "detector": "glotlid=ru", "date": "2026-08-10",
         "method": "int8-sweep", "side": "target"}
}
```

`side` says which direction the observation covers — `"target"` (the
default) means the model must not be asked to *write* the language,
`"source"` that it must not be asked to *read* it, `"both"` neither. One
does not imply the other: the MADLAD failure is target-side, and `cv -> en`
was not measured. A flag applies to the model's precision counterpart too,
because both precisions are one export and quantising a model does not
change which languages it can write.

A `Translator` reports both numbers:

```python
tx = load_translator(models=["madlad400-3b-mt-int8"], max_model_mb=None)
len(tx.available_languages)   # every tag some in-budget model claims
len(tx.unflagged_languages)   # the same, minus the claims known to be wrong
tx.flagged_languages
# {'cv': ('madlad400-3b-mt-int8: answers in ru',)}
```

`unflagged_languages` is the number worth quoting as coverage.
`flagged_languages` deducts a language only when **every** selected model
that can write it is flagged for it, so a flag on one of two providers costs
nothing.

The router removes the edge a flag names, so `en -> cv` raises `NoRouteError`
and quotes the flag. MADLAD keeps its other languages, and `cv -> en` still
routes. Another model that covers the language still serves it.

A flag does not rewrite the coverage claim: `cv` stays in MADLAD's
`languages`, so the library can still say *why* it refuses the language
instead of reporting it as unsupported. Every flag names an observation
somebody made; there is no heuristic that mints them.

`language_flags` is hand-curated. `scripts/registry/tables.py` lists it in
`HUMAN_OWNED_KEYS`, next to `notes` and `quality`, so a re-crawl of the Hub
cannot overwrite it.

## Choosing the path yourself

The cost model is a default, not a verdict. There are three ways to overrule
it:

```python
tx = load_translator()
for route in tx.routes("pt", "ru")[:3]:   # every viable route, ranked
    print(route)
```

Take one and hand it back, or skip routing altogether by naming a model:

<!-- doc-check: skip runs a 1.2 GB M2M100 download -->
```python
chosen = tx.routes("pt", "ru")[1]
tx.translate("olá", route=chosen)                                  # verbatim
tx.translate("olá", model="m2m100-418M-int8", src="pt", tgt="ru")  # pinned
```

A `Route` that came from `routes()` is already valid. One built by hand is not
checked by construction, and the mistake it invites is the expensive one: a
directional model accepts both tags of a backwards hop, because both are in its
code map, and translates in the direction it was trained in while reporting the
other. `TranslationGraph.validate_route` re-checks every hop against the
capability that will execute it — direction, chain continuity, endpoints, and
runnability — and raises `InvalidRouteError`:

<!-- doc-check: skip constructs a deliberately invalid route -->
```python
from linguonnx.translate.graph import Hop, Route

backwards = Route("hi", "en", (Hop("indictrans2-en-indic-dist-200M-int8",
                                   "hi", "en", "indictrans2", "MIT",
                                   "permissive", 480, False),))
tx.graph.validate_route(backwards)      # InvalidRouteError
```

`routes()` is bounded on purpose. It returns the top 10 by default (`limit=`),
and each leg of a multi-hop route contributes at most its best dedicated and
its best multilingual candidate. It is a curated ranking, not the full product
of every model combination. It returns `[]` for an unroutable pair rather than
raising; use `route()` when you want the `NoRouteError`.

## Language tags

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

A target is exact when `linguatag.maximize` gives the same tag for the
request and for the node. `en` maximizes to `en-Latn-US`, so `en-US` on the
`en` node is exact and `en-GB` is not. `pt` maximizes to `pt-Latn-BR`, so
`pt-BR` on the `pt` node is exact.

`Route.regional_hint` names a model that writes the requested region but that
the size cap, a licence filter or the cache rule leaves out. It is `""` when
no such model exists.

`translate()` logs the dropped region once for each pair of requested target
and node, for each `Translator`. The level is WARNING when the hint names a
model, and DEBUG when the hint is empty. `route()` logs nothing.

```python
r = tx.route("en", "es-CO")
r.tgt            # 'es'
r.requested_tgt  # 'es-CO'
r.regional_hint  # 'madlad400-3b-mt-es_419-int8 (4945 MB) writes es-419, above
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

## Why routing stays fast

The graph is mostly cliques — NLLB alone is a 202-language clique — so a naive
breadth-first search over materialised nodes would weigh around 200 pivots at
two hops and 40000 at three, nearly all of them pointless. Three bounds prevent
that:

- Pivot candidates are a **bounded, ordered list**: the pair's regional pivots,
  then the configured global preference, then every language that is an
  endpoint of a *dedicated* edge. A language reachable only through a
  multilingual model is never a useful pivot, because the same model already
  covers the pair directly, so it is pruned.
- Under `fewest_hops`, if any one-hop route exists, no two-hop route is
  enumerated at all.
- A two-hop route whose hops are the same multilingual model that already does
  the pair directly is dropped.

## Pivot choice

The pivot preference is data, not `en` hardcoded in the search. English is the
global default because that is where the bilingual training data is, but it is
a poor pivot inside the Iberian peninsula, where Spanish keeps far more of the
morphology and lexicon than English does.

`linguonnx/translate/graph.py` holds a global `DEFAULT_PIVOT_PREFERENCE` and a
per-language `REGIONAL_PIVOTS` table. You can override both:

```python
tx = load_translator(pivot_preference=("es", "en", "fr"))
```

### Ranking pivots by measured distance

A hand-written table only knows the pairs somebody thought of. Install the
optional extra and the same candidates get ordered by a measured linguistic
distance instead:

```bash
pip install linguonnx[distance]     # adds orthography2ipa
```

```python
tx = load_translator(pivot_ranking="auto")   # the default
# 'phonological' or 'table'
print(tx.pivot_ranking)
print(tx.route("pt", "eu").pivot_basis)
```

| `pivot_ranking=` | behaviour |
|---|---|
| `"auto"` (default) | phonological when `orthography2ipa` imports, table otherwise |
| `"phonological"` | demand the package; raise `ValueError` without it |
| `"table"` | curated order only, even when the package is installed |

Each candidate gets two leg distances, `src -> pivot` and `pivot -> tgt`, from
`orthography2ipa.distance.phonological_distance(...).combined`. They are ranked
by **the worse of the two legs first**, then by the total, then by table
position:

```
(max(first_leg, second_leg), first_leg + second_leg, table_index)
```

Output through a pivot is bottlenecked by the worse leg, so a candidate that
happens to sit very close to the source cannot buy its way past a bad second
leg. Ranking on the total alone would pick Galician as the `es -> ru` pivot,
purely because `es -> gl` is 0.10; the worst-leg rule picks Ukrainian, whose
leg into Russian is 0.23. For `pt -> eu` Spanish wins either way — its worst
leg is 0.25 against English's 0.45.

The total is a tiebreak rather than the primary key, and both are judgement
calls a benchmark could overturn.

Three limits are deliberate:

- The candidate **set** does not change. `REGIONAL_PIVOTS` plus the preference
  list plus the dedicated-edge endpoints still decide who is considered; the
  distance only reorders them, so the search stays as bounded as before.
- A language `orthography2ipa` does not know scores nothing, not zero. It keeps
  its table position and sorts after every candidate that does have a distance.
- Every pair is memoised, so a routing call never recomputes a distance.

`Route.pivot_basis` reports which ranking produced the path, so a route is
never ambiguous about where its pivot came from.

### CLDR distance was measured and rejected

`langcodes.tag_distance` looks like the obvious answer and is not. It is a
*locale-matching* score, built to pick which translation file to serve a user,
not to say how alike two languages are. It scores `pt -> es` and `pt -> en`
identically (84 each) and rates `pt -> gl` as distant as `pt -> en`. It cannot
rank pivots.

`orthography2ipa`'s `full_distance` and `ancestry_similarity` are also unused.
Their ancestry component is incomplete — every Romance medieval stage in the
dataset carries an empty ancestry list, so Ibero-Romance languages never meet
at a shared ancestor and `full_distance` ends up rating English closer to
Catalan than Spanish is. That data gap has to close before the switch is worth
making.

---
[← Prev](translate.md) · [Home](index.md) · [Next →](models.md)
