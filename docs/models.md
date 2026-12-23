# The model registry
<!-- agent-hint
covers: the model registry, the rule-based models and the sync workflow
source: linguonnx/model_index/, scripts/sync_registry.py
generated: no
verify: python -c 'import json, re; t=open("docs/models.md", encoding="utf-8").read().split("\n-" + "->\n", 1)[1]; E=json.load(open("linguonnx/model_index/translate.json", encoding="utf-8")); V=list(E.values()); s=t.split("The opus-mt pairs published")[0]; bad=[(m, c) for m, c in re.findall(r"^\| `([^`]+)` \|[^|]*\| (\d+), any-to-any", s, re.M) if len(E[m]["languages"]) != int(c)]; U={"MB": 1, "GB": 1000}; near=lambda x, v, u: abs(float(x) * U[u] - v) <= (0.5 if u == "MB" else 51 if len(x.split(".")[-1]) == 1 else 6); R=re.findall(r"^\| `([\w.-]+)` \|[^|]*\|[^|]*\| ([\d.]+) (MB|GB) \|", s, re.M); bad+=[(m, x) for m, x, u in R if m + "-int8" in E and not near(x, E[m + "-int8"]["size_mb"], u)]; b=[e["size_mb"] for e in V if e.get("size_mb", 0) > 8192]; assert len(R) > 10 and not bad, bad; assert "refuses %d fp32 exports, up to the %s MB" % (len(b), format(max(b), ",")) in t' && python scripts/check_docs.py docs/models.md && pytest -q test/test_docs.py test/test_models_docs_counts.py
see: contributing.md
note: install `.[test]` first, which has each extra that the examples need
-->

Two JSON files under `linguonnx/model_index/` say what exists: `lid.json` for
language identification and `translate.json` for translation. They hold 12 and
455 entries. Every ONNX entry names a HuggingFace repo, the exact files to
fetch, the languages covered, the licence and the size. A rule-based entry
names a Python function instead of files. See
[Rule-based models](#rule-based-models).

Both files are **generated**, not edited by hand. See
[Keeping it in sync](#keeping-it-in-sync) below for why that matters more than
it sounds.

## What is in the translation registry

455 entries is 225 int8 and 226 fp32 entries across 226 models, plus 4
rule-based entries. `load_translator()` defaults to `precision="int8"`. Pass
`precision="fp32"` or `precision=None` for both. A rule-based entry has no
weights and no precision, so the precision filter never removes it.

The size is that of the int8 files. A range that ends with "(fp32)" goes up to
the largest fp32 export of the row.

| model | arch | coverage | size (int8) | licence |
|---|---|---|---|---|
| `madlad400-3b-mt` | T5 (MADLAD) | 447, any-to-any | 4.9 GB | Apache-2.0 |
| `AKK-60m` | T5, instruction-prefixed | Akkadian (cuneiform and transliteration) ↔ English | 154 MB | Apache-2.0 |
| `AKK_300m` | UMT5, instruction-prefixed | Akkadian (cuneiform and transliteration) ↔ English | 748 MB | Apache-2.0 |
| `cuneiformBase-400m` | UMT5, instruction-prefixed | Akkadian, Sumerian, Hittite, Linear B (signs and transliteration) ↔ English; Hittite ↔ German | 1.3 GB | Apache-2.0 |
| `nllb-600M` | NLLB-200 | 201, any-to-any | 1.9 GB | **CC-BY-NC-4.0** |
| `m2m100-418M` | M2M100 | 100, any-to-any | 1.2 GB | MIT |
| `m2m100-1.2B` | M2M100 | 100, any-to-any | 2.3 GB | MIT |
| `m2m100-418M-smugri` | M2M100 | 8, any-to-any: English, Estonian, Finnish, Latvian, Livonian, Võro, Northern Sami, Southern Sami | 1.2 GB | MIT |
| `liv4ever-mt` | Marian, multi-target | 4, any-to-any (en, et, lv, Livonian) | 571 MB | Apache-2.0 |
| `indictrans2-en-indic-1B` | IndicTrans2 | English → 25 Indic tags, **one-way** | 1.8 GB | MIT |
| `indictrans2-en-indic-dist-200M` | IndicTrans2 | English → 25 Indic tags, **one-way** | 480 MB | MIT |
| `indictrans2-indic-en-dist-200M` | IndicTrans2 | 25 Indic tags → English, **one-way** | 342 MB | MIT |
| `indictrans2-indic-indic-dist-320M` | IndicTrans2 | 25 Indic tags, any-to-any | 532 MB | MIT |
| `aina-es-oc` | NLLB fine-tune | Spanish → Aranese, **one-way** | 1.9 GB | **CC-BY-NC-4.0** |
| `aina-translator-*` (18) | Marian / M2M100 / NLLB fine-tune | one pair each; ca↔{de, en, es, fr, it, pt, zh}, eu → ca, gl → ca, es → {an, ast} | 1.58 GB – 2.35 GB | Apache-2.0; **es-an, es-ast: CC-BY-NC-4.0** |
| `nos-coda_iacobus-*` (6) | OpenNMT | one pair each; en/es/pt → gl, es↔pt, en↔es | 499 MB – 814 MB | MIT |
| `nos-mt-*` (7) | OpenNMT | one pair each; en↔gl, es↔gl, es → {arg, arn, ast} | 445 MB – 747 MB | MIT |
| `mt-hitz-*` (6) | Marian | `ca-eu`, `en-eu`, `es-eu`, `eu-en`, `eu-es`, `gl-eu` | 90 MB – 153 MB | Apache-2.0 |
| `m2m100_418M_*` African fine-tunes (18) | M2M100 | one pair each; fr↔{bam, bbj, ewe, fon, mos}, en↔{hau, ibo, lug, nso} | 1.21 GB – 4.76 GB (fp32) | Apache-2.0 for the `nso` pair; **AFL-3.0 for the rest** |
| `nllb_200_distilled_600m-*` (6) | NLLB-200-600M fine-tune (DSFSI) | one pair each; en↔{am, yo, zu} | 1.90 GB – 7.41 GB (fp32) | **non-commercial** (fine-tune of NLLB-200), Apache-2.0 card |
| `translate-eus-cat`, `translate-oci-cat` | Pegasus (fast) | `eu-ca`, `oc-ca` | 590 MB each | MIT |
| `arat5-arabic-dialects-translation` | T5 (fast), AraT5 fine-tune | 12 Arabic varieties → Modern Standard Arabic (`ar`), **one-way**: acm, aeb, afb, apc, apd, arq, ars, ary, arz, ayl, ayn, ayp | 2.0 GB | Apache-2.0 |
| `vinai-translate-vi2en-v2` | mBART fine-tune | Vietnamese → English, **one-way**; fp32 only, no int8 | 3.5 GB (fp32) | **AGPL-3.0** |
| `opus-mt-*` (124) | Marian | one pair each | 78 MB – 2.34 GB (fp32) | Apache-2.0 or CC-BY-4.0 |
| `afrigloss-opus-mt-*` (14) | Marian fine-tune | one pair each; en → {ee, ha, ig, sn, sw, tw, yo}, fr → {ee, ha, ig, sn, sw, tw, yo} | 216 MB – 904 MB (fp32) | **CC-BY-NC-4.0**; fr-ee, fr-ha, fr-ig, fr-sn: Apache-2.0 |
| `afrigloss-nllb-600m`, `-1.3b` | NLLB-200 fine-tune | {en, fr} → {ee, ha, ig, sn, sw, tw, yo}: 14 directions | 1.9 GB – 11.9 GB (fp32) | **CC-BY-NC-4.0** |
| `IbRo-nllb` | NLLB-1.3B fine-tune | es ↔ {an, ast, ca, gl, oc (Aranese)}, ca ↔ oc: 12 directions | 3.04 GB – 11.9 GB (fp32) | **non-commercial** (fine-tune of NLLB-200), Apache-2.0 card |
| `Plume32k`, `Plume128k` | Gemma decoder-only (`causal-lm`) | ca ↔ {de, en, es, eu, fr, gl, it, pt}: 16 directions | 2.76 GB – 10.0 GB (fp32) | Apache-2.0 |
| `madlad400-3b-mt-oc_aranes`, `-ast-an-oc_aranes` | MADLAD-400-3B fine-tune | {ca, en, es, fr} ↔ oc (Aranese): 8 directions; {ca, en, es, fr} ↔ {an, ast, oc}: 24 directions | 4.95 GB – 19.7 GB (fp32) | Apache-2.0 |
| `madlad400-3b-mt-es_ES`, `-es_419` | MADLAD-400-3B fine-tune | every MADLAD language → `es-ES`, or → `es-419` | 4.95 GB – 19.7 GB (fp32) | Apache-2.0 |
| `desacordo-pt-PT` | rules (Python package) | Portuguese → European Portuguese (`pt-PT`), words only, **one-way** | 0 MB, nothing to download | Apache-2.0 |
| `pt2barranquenho` | rules (Python package) | Portuguese → Barranquenho (`ext-PT-x-barranco`), **one-way** | 0 MB, nothing to download | Apache-2.0 |
| `pt2mirandese` | rules (Python package) | Portuguese → Mirandese (`mwl`), **one-way** | 0 MB, nothing to download | Apache-2.0 code, **CC-BY-SA-4.0 word lists** |

The opus-mt pairs published as int8:

```
af-en  ar-en  az-en  bg-en  bn-en  ca-en  ca-es  ca-fr
ca-it  ceb-en  cs-en  cy-en  da-en  de-en  en-af  en-ar
en-az  en-bg  en-ca  en-cs  en-cy  en-da  en-de  en-el
en-es  en-et  en-eu  en-fi  en-fr  en-ga  en-gl  en-gmq
en-he  en-hi  en-hu  en-hy  en-id  en-is  en-it  en-ko
en-ml  en-mr  en-nl  en-pl  en-pt  en-ro  en-ru  en-sk
en-sq  en-sv  en-ti  en-tr  en-uk  en-ur  en-vi  en-xh
en-zh  es-ca  es-en  es-eu  es-gl  et-en  eu-en  eu-es
fi-en  fr-ca  fr-en  ga-en  gl-en  gl-es  gl-pt  gmq-en
hi-en  hu-en  hy-en  id-en  is-en  it-en  itc-itc  ja-en
ka-en  ko-en  lv-en  mg-en  mk-en  ml-en  mr-en  mt-en
nl-en  pa-en  pl-en  pt-ca  pt-en  pt-gl  ru-en  sk-en
sm-en  sn-en  sq-en  st-en  sv-en  tc-base-en-sh  tc-big-cat_oci_spa-en  tc-big-el-en
tc-big-en-cat_oci_spa  tc-big-en-el  tc-big-en-ro  tc-big-en-zle  tc-big-gmw-gmw  tc-big-he-en  tc-big-itc-itc  tc-big-sh-en
tc-big-zle-en  th-en  tl-en  tn-en  tr-az  tr-en  ts-en  uk-en
ur-en  vi-en  xh-en  zh-en
```

Together they reach 591 languages over the default graph on a base install,
and 606 with every extra. MADLAD supplies most
of the tail: nearly three hundred languages that no other model here has.

Forty-six entries are non-commercial and out of the default graph:
`nllb-600M`, `aina-es-oc`, `aina-translator-es-an`, `aina-translator-es-ast`,
`afrigloss-nllb-600m`, `afrigloss-nllb-1.3b`, ten of the
`afrigloss-opus-mt-*` pairs, the six `nllb_200_distilled_600m-*` pairs and
`IbRo-nllb`, in both precisions.

The last seven models have Apache-2.0 cards, but they are fine-tunes of
NLLB-200, which is CC-BY-NC-4.0. See [licences.md](licences.md).

The `m2m100_418M_*` African fine-tunes carry Apache-2.0 for the `en-nso` and
`nso-en` pair, and AFL-3.0 for the other sixteen. AFL-3.0 grants use, modification
and redistribution but adds a patent-retaliation clause and a naming
restriction absent from Apache-2.0 and MIT, so it needs the same care as a
non-commercial licence when a downstream project sets its own terms.

Sizes are the sum of the blobs an entry actually references, not the repo
total: these repos also carry a `decoder_model_merged.onnx` that `linguonnx`
never downloads.

`opus-mt-en-ko` and `liv4ever-mt` were trained with separate source and
target vocabularies. Their repos carry the source ids in `vocab.json` and the
target ids in `target_vocab.json`, and the entry names both. Decoding with
`vocab.json` alone gives text unrelated to the input.

Three opus-mt group models translate **from English only**, into the
languages their vocabulary carries a `>>xxx<<` token for:
`opus-mt-tc-big-en-zle` (be, ru, rue, uk), `opus-mt-en-gmq`
(da, fo, is, nb, nn, sv) and `opus-mt-tc-big-en-cat_oci_spa` (ca, es, oc).
The token set names the target side. The encoder reads English and nothing
else. `opus-mt-tc-big-en-zle` also carries `>>orv<<`/`>>orv_Cyrl<<` (Old East
Slavic) in its vocabulary, but both produce modern Russian, so neither is
claimed.

## What is in the LID registry

| model_id | labels | size | licence |
|---|---|---|---|
| `glotlid` / `glotlid-int8` | 2102 | 1.68 GB / 425 MB | Apache-2.0 |
| `lid176` / `lid176-int8` | 176 | 131 MB / 33 MB | CC-BY-SA-3.0 |
| `lid218e` / `lid218e-int8` | 218 | 1175 MB / 295 MB | **CC-BY-NC-4.0** |
| `openlid` / `openlid-int8` | 201 | 1.23 GB / 310 MB | GPL-3.0 |
| `openlid-v2` / `openlid-v2-int8` | 200 | 1.22 GB / 305 MB | GPL-3.0 |
| `afrolid_1.5` / `afrolid_1.5-int8` | 518 | 1.15 GB / 313 MB | Apache-2.0 |

Each fastText entry also carries the `loss` the model was trained with, which
is how `linguonnx` knows to walk a Huffman tree for lid.176 rather than
reading softmax outputs. AfroLID's entry names the `transformer-onnx` engine
instead. See [detect.md](detect.md).

## Rule-based models

A rule-based model is a Python package that translates with hand-written
rules. It has no ONNX graph, no files and no download, so its registry entry
has `arch: "rules"` and `size_mb: 0`. The entry's `callable` names the
function, as `module:function`, and its `extra` names the linguonnx extra that
installs the package.

`pt2barranquenho` translates European Portuguese into Barranquenho, the
language of Barrancos. The graph node is the locale key `ext-PT-x-barranco`.
`linguonnx` accepts it in any case, gives it back as `ext-PT-x-barranco` and
never reads it as Extremaduran (`ext`). The input `ext-PT-x-barrancos` gives
the same node.

The rules translate one line at a time. `linguonnx` gives each line of the
input to `pt2barranquenho.translate` and keeps the line breaks. The rules keep
`{slots}` unchanged. Names change like any other word: *Lisboa* becomes
*Lihboa*.

The direction is one-way: no model translates out of Barranquenho. Any source
that reaches Portuguese reaches Barranquenho in one more hop:

This example needs the `rules` extra (`pip install linguonnx[rules]`):

```python
from linguonnx.translate import load_translator

tx = load_translator()
print(tx.route("en", "ext-PT-x-barranco").model_ids)
# ('opus-mt-en-pt-int8', 'desacordo-pt-PT', 'pt2barranquenho')
```

The entry states its input variety as `"source_variety": "pt-PT"`. When the
text is not known to be `pt-PT`, the router puts the word converter
`desacordo-pt-PT` in front of the translator. See
[translate.md](translate.md#selecting-the-target-language-per-architecture).

`pt2mirandese` translates European Portuguese into Mirandese (`mwl`), the
same way: one line at a time, `{slots}` kept, one-way. Its code is Apache-2.0
and its word lists include CC-BY-SA-4.0 data, so the entry's tier is
`share-alike`. Its entry also states `"source_variety": "pt-PT"`. Mirandese is also covered by MADLAD-400 and the two opus-mt
Italic group models, `opus-mt-itc-itc` and `opus-mt-tc-big-itc-itc`. When the
package is not installed, `pt -> mwl` routes through those instead.

The package comes from the `rules` extra:

```bash
pip install "linguonnx[rules]"
```

Without the package the entry stays in the registry, but it cannot run. The
router then refuses the pair, and the error names the extra. See
[routing.md](routing.md#coverage-and-runnability-are-separate).

## Reading the registry from Python

```python
from linguonnx.model_manager import list_models, registry_entry

entry = registry_entry("opus-mt-pt-en-int8", kind="translate")
print(entry["arch"], entry["pair"], entry["license"], entry["size_mb"])
# marian ['pt', 'en'] Apache-2.0 172

print(len(list_models(kind="translate")), len(list_models(kind="lid")))
# 455 12
```

## The download cache

Files are cached under `$LINGUONNX_CACHE/models/<model_id>/`, defaulting to
`~/.cache/linguonnx`. The variable is read once at import, so set it before
importing linguonnx. Point it at bulk storage on a server: the whole
translation registry is well over 100 GB, and a symlink at `~/.cache/linguonnx`
is not a substitute: it is invisible to anyone reading the code and the root
disk fills up the moment it goes missing or a service runs as another user.

Downloads go
through `huggingface_hub.hf_hub_download`, which does its own resumable and
checksummed download, and are then copied into the cache atomically, written
to a temp sibling and `os.replace`'d into place, so a killed process never
leaves a truncated file at the final path. A zero-byte file there is always
treated as "not cached" and fetched again.

The temp name is unique per process and per call. That is what makes the
guarantee hold when two workers cold-start the same model at the same time:
they write to different temp files, and the second `os.replace` publishes a
complete file. A shared temp name lets them interleave, and the result is a
corrupt file that is not zero bytes, which no later run would notice.

A registry filename must stay inside its model's cache directory. Absolute
paths and `..` components are refused, so an edited registry file cannot turn
a download into a write anywhere else on the host.

### Pinning and verification

If a registry entry carries a `revision` (a commit SHA — HuggingFace tags and
branches are mutable, so they pin nothing), it is passed to the hub, and every
client then fetches the same bytes. If an entry carries a `sha256` map, each
downloaded file is verified against it and a mismatch raises before anything is
published to the cache. Both fields are optional. `scripts/sync_registry.py`
writes `revision` for every entry that has an `hf_repo`: it is the commit sha
of the repo at the time of the crawl. It does not write `sha256` yet.

### Download budget and warm-up

A cold fetch bigger than `LINGUONNX_MAX_DOWNLOAD_MB` raises
`DownloadTooLargeError` instead of holding a request thread for an hour on a
slow link. The default of 8192 refuses 12 fp32 exports, up to the 19,747 MB of
`madlad400-3b-mt`, and no int8 model. Set it
lower on a server where the request path must stay predictable. `0` disables
the check. A warm cache never trips it.

To keep downloads off the request path entirely, warm the cache at startup:

```python
from linguonnx.model_manager import prefetch

prefetch("glotlid-int8")
prefetch("opus-mt-pt-en-int8", kind="translate")
```

`prefetch()` ignores the budget, because it does not run in a request.

### How many models stay loaded

A `Translator` keeps at most `model_cache_size` loaded models alive, four by
default, and evicts the least recently used one. Eviction drops the cache's
reference, which releases that model's three ONNX sessions once nothing else
holds it, so a request still decoding through an evicted model keeps working,
and its sessions go when it finishes.

The bound matters because the whole default graph is 206 models and about
151 GB. Without it, a long-lived server that routes over many language pairs
converges on loading all of them, gets OOM-killed, restarts cold, and pays
every download again.

```python
from linguonnx import load_translator

tx = load_translator(model_cache_size=8)   # more RAM, fewer reloads
# the model with the oldest use comes first
print(tx.loaded_models)
```

Raise it when one process serves a few hot pairs and has the RAM. Lower it on a
small device. An evicted model reloads from the disk cache on next use, so
eviction costs session-build time, not a download.

### Bounding the cache by size

`model_cache_size` counts models, and models are not the same size: four
Marian models are about 1.4 GB, four MADLAD-400-3B are about 20 GB. Set
`max_loaded_mb` to bound the cache in megabytes as well as in models.

```python
tx = load_translator(model_cache_size=8, max_loaded_mb=2000)
# the declared MB that the cache retains
print(tx.loaded_mb)
```

Whichever limit binds first evicts. `loaded_mb` sums the registry's declared
`size_mb`, not measured RSS: the sessions are memory-mapped, so real RSS
climbs as a model is used and does not fall when it stops being used, and you
cannot evict against a number that moves under you.

Declared size is a *proxy*. Peak RSS is larger than the declared size, and
the ratio is higher for a small model, because a fixed per-process cost
dominates a small model and is noise for a large one. The sizing formula below
uses a planning factor of **2** for that ratio. The factor is a choice that
leaves room, not a measurement. Measure RSS on the target host before you
shrink it.

A model larger than the whole budget still loads. Refusing it would delete a
language rather than shrink a cache, and the models covering the long tail are
exactly the ones no small budget admits.

### What actually bounds memory

**`max_loaded_mb` bounds what the cache retains. It does not bound peak RSS,
and no cache setting can.** A model being translated through is resident
because a thread is decoding with it, not because the cache kept it. Evicting
it frees nothing while that thread runs.

So the honest formula for peak resident memory is:

```
peak RSS  ~=  2 x ( max_loaded_mb + concurrency x largest declared size in flight )
```

The factor of 2 already contains the per-process overhead, so overhead is
*not* a separate term. Adding it again double-counts.

The `concurrency x largest` term dominates, and concurrency is set by your web
server, not by this library. `ovos-translate-server` declares its endpoints as
synchronous `def`, so Starlette runs them on its default threadpool. Many
concurrent requests for different language pairs will make that many models
resident, whatever `model_cache_size` and
`max_loaded_mb` say.

Bound that term with `max_concurrent_translations`. Requests over the limit
wait for a slot instead of loading another model.

#### Sizing for a 12 GiB host

**Size from the largest model a route can reach, not from `max_loaded_mb`.**

The default graph contains **MADLAD-400-3B: 4945 MB declared, Apache-2.0,
int8**. It is permissively licensed, so it is *not* excluded by
`include_noncommercial=False`, and it covers the long tail of languages, so
routing reaches for it exactly when nothing smaller can serve a pair. One
MADLAD in flight needs 2 x 4945 = **9890 MB**. On a 12 GiB (12288 MB) host
that leaves about 2.3 GiB, and a *second* concurrent MADLAD needs 19780 MB in
total, so the box OOMs on the second concurrent request.

That gives two supportable configurations, and concurrency alone is not enough
for either:

**A. MADLAD reachable — concurrency must be 1**

| Setting | Value | Why |
|---|---|---|
| `max_concurrent_translations` | **1** | `2 x 4945` = 9890 MB; ~2.3 GiB spare |
| `max_loaded_mb` | 500 | `2 x (500 + 4945)` = 10890 MB, still inside |
| container `mem_limit` | 12 GiB | the backstop; keep it |

Serving one request at a time is a real cost. If that is unacceptable, use B.

**B. Cap the routes, then raise concurrency** *(recommended)*

`max_model_mb` is the lever that actually helps here, because it removes the
worst case instead of serialising against it. It applies **before anything is
loaded**, at routing time.

| Setting | Value | Why |
|---|---|---|
| `max_model_mb` | 1300 | drops MADLAD; largest reachable is ~1207 MB |
| `max_concurrent_translations` | 3 | `2 x (1500 + 3 x 1207)` = 10242 MB |
| `max_loaded_mb` | 1500 | retained set |
| container `mem_limit` | 12 GiB | the backstop; keep it |

Drop to `max_concurrent_translations=2` for a comfortable 7.6 GiB (7828 MB) if the host
does anything else at all.

```python
tx = load_translator(
    max_model_mb=1300,               # removes the worst case
    max_loaded_mb=1500,              # steady-state cache ceiling
    max_concurrent_translations=2,   # bounds models in flight
)
```

Setting `max_model_mb` costs coverage: a language that only MADLAD serves
becomes unroutable. `oversize_fallback=True` softens that. Every pair a
smaller model can serve still uses it, and only a pair nothing under the cap
covers escalates, but an escalated route puts MADLAD back in flight, so size
for case A if you enable it.

**Keep the container memory limit whatever these settings say.** It is the
only bound that holds when an assumption here is wrong, and a limit that
restarts one container beats a host that OOM-kills an arbitrary process.

## Keeping it in sync

Exports land in the `OpenVoiceOS-Model-Exports` HuggingFace org faster than anyone can copy
file lists into JSON, and a stale registry is not a cosmetic problem. A missing
entry makes a language pair route the long way round. A *wrong* entry makes the
router pick a model that cannot do the pair, which then answers fluently in the
wrong language and raises nothing.

So the registries are regenerated from the Hub:

```bash
python scripts/sync_registry.py            # rewrite both registries
python scripts/sync_registry.py --check    # exit 1 if the committed JSON drifted
```

`--check` writes nothing and exits 1 on drift. It reads each repo at the
`revision` that its entries pin, so a later push to a repo is not drift. Add
`--offline` to skip the Hub: the check then confirms that every entry with an
`hf_repo` has a 40-character hex `revision` and that `test/data/hub_revisions.json`
(the cached listing of repo to revision) equals the registry. It prints which entries are new
and which are stale, so "someone published a model and forgot the registry"
shows up as a failing check instead of a silent gap. Re-running the generator
on an unchanged Hub produces a byte-identical file.

It needs a network and a full crawl of the export organisation's repos, so no workflow runs it. It is a
command a maintainer runs, not a gate CI applies. Everything that *can* be
checked offline against the committed registry is a test in
`test/test_registry_sync.py`, and those do run in CI.

A sync never destroys hand-verified work. The script owns the fields it
derives from the Hub (`GENERATED_KEYS` in `scripts/registry/tables.py`: the file
listing, the licence, the size, the `>>xxx<<` coverage read out of each
export's own `vocab.json`), and may overwrite or remove those. Every other
field in an entry is carried across untouched, whether or not anyone declared
it. `notes` and `quality` go further and win outright: the script writes a
default one-line `notes`, but the committed text may carry a caveat somebody
found by reading 100 translations, and `quality` holds chrF numbers measured
against a FLORES-200/MAFAND reference that no crawl can re-derive.

Where the generator disagrees with a curated field, the curated value is kept
— and the value the generator wanted is committed too, to
`model_index/<kind>_overruled.json`. That file is what stops a curated field
from freezing the entry: the registry text does not move when an upstream
card is rewritten, so nothing else reports it, but `_overruled.json`
changes and `--check` fails on it like any other drift (`OVERRULED-DRIFT` on
stderr). Clearing it is the normal loop: run the sync, read the diff, fold in
anything real, commit. Failing on the disagreement itself would never clear: a
curated note differs from the generated one by definition.

Fields in neither list (a typo'd `note`, or one whose generator was deleted)
are preserved and printed with a `CURATED` prefix. They are immortal by
design. The print is so they are not also invisible.

`human_owned_losses` refuses to write if a run would fail to reproduce a
curated value, naming each entry and field. It is a tripwire on the merge
function, not a runtime guard: while `merge_preserving` is correct it cannot
fire, because the merge copies exactly the set of keys it inspects. It exists
because that function is the thing that broke.

The allow-list is of generated keys, not of human ones, on purpose: a list of
human-owned keys fails silently the first time somebody curates a field nobody
remembered to add to it. Adding a derived field means adding it to
`GENERATED_KEYS`. The script refuses to run until you do.

A rule-based model is not a Hub repo, so the crawl never finds it. The script
adds every entry in its `RULE_BASED_MODELS` table to each generated registry.
The merge then keeps the entry like any other generated entry. A rule-based
entry added to `translate.json` by hand, and not to that table, is removed by
the next sync.

See [routing.md#measured-quality](routing.md#measured-quality) for what
`quality` means and how it is used.

Every repo the script refuses is written to `linguonnx/model_index/skipped.json`
alongside the registries, with the reason. A skip must not go only to stderr:
`--check` diffs the committed registry against a fresh one, and a repo that
fails extraction on every run is missing from both sides of that diff every
time, so only `skipped.json` shows it.

### What is derived from where

Everything the Hub can answer is read from the Hub, never typed out:

| field | source |
|---|---|
| `arch` | `config.model_type` from the repo's own config; then the tokenizer files. A repo with `vocab.json` reads ids straight out of it (M2M100); one without uses fairseq's `id = sp_id + 1` (NLLB). |
| `license` | `cardData.license` when the card has YAML front matter, else the `**License:**` line in the README body — most opus-mt exports have no front matter. |
| `languages` | `additional_special_tokens` in the model's own `special_tokens_map.json`. |
| `pair` | The repo name, cross-checked against the base model named in the card. Never a language *family*: `itc`, `sla`, `mul` and the other ISO 639-5 collection codes are refused as pair sides, and the repo takes the group-model path below. |
| `target_token_template` | For a model that picks its target with a prefix token. The token set is read from the model's own vocabulary — `<2xx>` for MADLAD and `liv4ever-mt`, `>>xxx<<` for the opus-mt group models. |
| `native_codes` | Every entry has this table. It has one row for each language the entry routes, from the BCP-47 tag that the graph uses to the code that the model reads: `it` → `ita` for an opus-mt group model, `es` → `spa_Latn` for an NLLB fine-tune, `en` → `en` when the two are the same. The sync writes every code in `pair`, `languages`, `src_languages` and `tgt_languages` as BCP-47 and moves the model's spelling into this table. The runtime reads only this table, and a tag without a row is not supported. |
| `prefix_templates` | **Not** derived — hand-transcribed from the model card into `T5_PREFIX_MODELS`, for an instruction-prefixed T5/UMT5. The instruction that selects a direction is prose in the card's own "Instructions" list; nothing in the artifacts records it, and the wording is not symmetric between directions. The script refuses a `umt5` repo it has no transcription for rather than guessing one. |
| `directions` | **Not** derived — hand-transcribed into `MULTILINGUAL_LANGUAGE_OVERRIDES` from the card's list of trained directions, as `[src, tgt]` pairs. For a fine-tune trained on a few directions over its languages: `IbRo-nllb` has 6 languages and 12 directions, all through Spanish except Catalan ↔ Aranese. The router offers only those edges. |
| `size_mb` | Summed blob sizes of the files the entry actually references. Load-bearing twice over: it breaks ties in the route ranking, and it is what `max_model_mb` compares against, so an entry that under-reports its size gets routed onto hosts that cannot afford it. See [routing](routing.md#size-budget). |
| `runnable` | Written as `false`, with an `unrunnable_reason`, for an architecture whose inference pipeline this library does not implement. The router excludes those models. Delete the architecture from `UNRUNNABLE_ARCHS` in the script when its pipeline lands. |

There is no third fallback for the licence. A repo whose licence cannot be read
is skipped, because "probably Apache" is not a licence claim this library is
willing to publish on someone else's behalf.

**Two tokenizer shapes under one architecture.** An instruction-prefixed T5
usually ships a `spiece.model`, and its `added_tokens.json` is not optional:
the cuneiform signs are not SentencePiece pieces, so an export read without
that file turns every sign in the input into `<unk>` and the model answers the
result fluently. `cuneiformBase-400m` ships no SentencePiece model at all and
keeps its whole vocabulary in a `tokenizer.json`, which linguonnx reads with
its own Unigram implementation rather than by taking the `tokenizers`
dependency. An export with neither shape complete is skipped rather than
registered half-readable.

That reader implements a Unigram lattice and nothing else. An export whose
`tokenizer.json` declares a normaliser is refused, not approximated. A
normaliser rewrites the text before segmentation, and ignoring one produces a
plausible tokenisation of a string the model was never given.

**Glossary fine-tunes.** The `afrigloss-opus-mt-*` models are AfriSpeech
fine-tunes that keep a glossary term written in angle brackets. A term marked
`<term>` in the input comes back inside angle brackets, and the model can
change the term itself. Plain input gives plain output. `en-yo` keeps the
`>>yor<<` token of its base vocabulary but was trained without it, so its entry
sends no target token. Only an `opus-mt-*` entry takes a target token from its
vocabulary.

**Text tokens.** The `afrigloss-nllb-*` exports ship a `tokenizer.json` that
adds `"\n"` as a text token, id 256204. Its content normalises to a space, so
the token matches every space of the input, and the models were trained on
that encoding. The encoder puts the token before each word but the first,
and once for leading or for trailing whitespace, as the `tokenizers` library
0.x does. linguonnx does this from SentencePiece, so these entries need no
extra. The decoder reads the token as a word break, so the output has one
space between words.
The `afrigloss-nllb-*` models also keep a `<term>` in angle brackets, as the
`afrigloss-opus-mt-*` models do.

**Tokenizer clean-up.** An NLLB export whose `tokenizer_config.json` sets
`clean_up_tokenization_spaces` gets the `transformers` clean-up after decoding:
no space before `.`, `,`, `?` and `!`, and English contractions joined.
`IbRo-nllb` emits a separate full-stop piece in Asturian and relies on it. The
registry records the file only for an export that sets the flag.

**Arabic varieties.** `arat5-arabic-dialects-translation` rewrites dialectal
Arabic as Modern Standard Arabic. Its input carries no dialect label and no
prefix, and its `tokenizer.json` holds a BPE model, so it loads through the
`tokenizers` package (`fast-tokenizers` extra). The card names no varieties.
The training data is MADAR's 25 city dialects plus a Levantine and Maghrebi
corpus, and the registered sources are the varieties whose city blocks in that
data are named by their own dialect features. Hijazi, Omani and Saidi Arabic
are in the data too but are not registered, because which block holds each is
not settled. The `tokenizer.json` also sets truncation at 64 tokens, which
`transformers` ignores unless asked. Linguonnx switches it off the same way.

**Valencian.** `IbRo-nllb` also has a Valencian token, `val_Latn`, which the
registry does not register. The router treats `ca-valencia` as `ca`, so a
Valencian request uses the Catalan models, small ones included.

**MADLAD fine-tunes.** Ugiat's MADLAD-400-3B fine-tunes keep every `<2xx>`
piece of the base vocabulary. Registered by vocabulary, each would cover all
447 MADLAD languages and, as the more recent upload, win every tie against
`madlad400-3b-mt`. `MADLAD_FINETUNES` in `scripts/registry/tables.py` holds the
coverage each card states, and the crawler checks that every new piece it
names is in the export's `spiece.model`. Aranese is `oc`, selected with
`<2oc_aranes>`. The regional Spanish models translate into `es-ES` or `es-419`
only, from every language of the base vocabulary.

**Instruction prefixes.** A model that picks its task with a sentence rather
than a token can only do what it has an instruction for, and those do not have
to be symmetric — Thalesian's Akkadian models translate and transliterate
cuneiform into Latin transliteration, but were given no instruction for the
reverse. So the registered instructions *are* the coverage claim: the router
builds its edges from `prefix_templates` and offers nothing else, which is why
a missing transcription is a skip rather than a default. Declared as a plain
any-to-any `languages` list, the router would offer the one direction the
model cannot do, and the model would answer it anyway.

Neural transliteration between `akk` and `akk-Latn` is a translation route
here, not a substitute for a deterministic sign mapping.

### Two things the script refuses to guess

**Group models.** A repo called `opus-mt-en-pl-onnx` is an export of
`opus-mt-en-sla`, a model that serves several Slavic languages from one decoder
and needs a `>>pol<<` prefix token on the input. The script cross-checks the
repo name against the base model named in the card. When the target side
disagrees it records the `target_token` the export was verified against, and
skips the repo entirely if the card does not show one. Publishing a coverage
claim that cannot be honoured is worse than publishing nothing.

That name test is not enough on its own. `Helsinki-NLP/opus-mt-en-ar` is named
as a pair, so the test stays quiet, and its vocabulary still carries
`>>ara<<`, `>>ara_Latn<<`, `>>arq<<`, `>>arq_Latn<<` and `>>arz<<`: one target
language with several varieties. With no token, "cancel the alarm" comes back
as the single word "this". So the export's own `vocab.json` is read for every
pair as well, and a token is recorded only when exactly one of its `>>xxx<<`
tokens is the pair's target language.

A script subtag that is the language's default script is the same target as
no script. `opus-mt-en-zh` carries `>>cmn<<` and `>>cmn_Hans<<`, two spellings
of `zh`, so it records no token: with `>>cmn<<` alone its output carries
subtitle markup and stray English. A token in another script or of another
language is a different target. `>>ara_Latn<<` does not compete with
`>>ara<<`, and `>>pob<<` does not compete with `>>por<<`. The pairs that record
a token this way, each measured with and without it:

| Entry | Token | Without the token |
|---|---|---|
| `opus-mt-en-ar` | `>>ara<<` | "cancel the alarm" becomes "this" |
| `opus-mt-en-bg` | `>>bul<<` | "cancel the alarm" becomes "switch ON the alarm" |
| `opus-mt-en-vi` | `>>vie<<` | "cancel the alarm" repeats one word to the length limit |
| `opus-mt-en-pt` | `>>por<<` | Brazilian forms; with the token, European nouns, but mostly Brazilian grammar and words |

`opus-mt-en-pl` carries `>>pol<<` from the name test, not from this reading.
`>>pob<<` is Brazilian Portuguese. It is not the entry's `target_token`. The
entry records it as `regional_target_tokens: {"pt-BR": ">>pob<<"}`, and a
request for `pt-BR` selects it. A request for `pt` or `pt-PT` keeps `>>por<<`.

[`benchmarks/pt_variant/`](../benchmarks/pt_variant/models.tsv) holds a
measurement of three models on 30 English sentences. Each sentence has one
marker that differs between European and Brazilian Portuguese. Of the 30
markers, 24 separate the varieties for `opus-mt-en-pt-int8`.

- `opus-mt-en-pt-int8`, `pt-BR` (`>>pob<<`): 24 Brazilian, 0 European.
- `opus-mt-en-pt-int8`, `pt-PT` (`>>por<<`): 10 European, 14 Brazilian. The
  output keeps European nouns such as "autocarro", "comboio" and "telemóvel",
  but it uses Brazilian grammar ("estou comendo") and many Brazilian words
  ("usuário", "tela", "café da manhã").
- `nos-coda_iacobus-en-pt-int8` sends no token. It gives the same output for
  both targets: 16 Brazilian, 0 European. The output has `<unk>` in 13 of 30
  sentences for each target.
- `m2m100-418M-int8` serves only `pt`, so `pt-PT` and `pt-BR` raise
  `NoRouteError`. For `pt`: 18 Brazilian, 2 European.

None of these three models gives European Portuguese. `nllb-600M-int8` and the
fp32 twins `opus-mt-en-pt` and `nos-coda_iacobus-en-pt` are not measured.

With the `rules` extra installed, a `pt-PT` request gets one more hop: the
entry `desacordo-pt-PT` runs three `desacordo_ortografico` steps on the
output of the model: `convert_vocabulary` changes the Brazilian words that its
cited table holds, `convert` changes the spelling (contato to contacto), and
`convert_grammar` changes *haver* with a participle to *ter*, *estar* with
a gerund to *estar a* with an infinitive, and puts a clitic after the verb
("deve se registar" to "deve registar-se", "Me desculpe" to "Desculpe-me"). With
desacordo_ortografico 1.2.0a1 and tugalex 3.10.2a3 it changes 14 of the 30
saved `pt-PT` outputs: European markers go from 10 to 24, and Brazilian
markers from 14 to 0
([`converter.json`](../benchmarks/pt_variant/converter.json), written by
`benchmarks/pt_variant_converter.py`). The pair table is in tugalex, so a newer
tugalex converts more words.

The converter keeps `{slots}`, web addresses, e-mail addresses and a
capitalised name. Its known limits, with desacordo_ortografico 1.2.0a1 and tugalex 3.10.2a3:

- It chooses the sense of a word from cue words in the sentence: a painter's
  "tela" stays, and the "tela" of a phone becomes "ecrã". A sentence with no
  cue word can get the wrong sense.
- An adjective agrees with a converted noun only when it is the next word and
  is on a closed list: "A minha tela nova" becomes "O meu ecrã novo", but "A
  tela está quebrada" keeps "quebrada".
- A clitic stays before the verb after a word that attracts it ("Não se
  preocupe"), with a subject pronoun ("eu me sento") and in the future and
  conditional.
- It adds no article: "Tomei café da manhã" becomes "Tomei pequeno-almoço".

A caller who does not want the converter asks for `pt`, or pins the model
with `model=`.

The entry `desacordo-pt-BR` runs the same function from `pt-PT` to `pt-BR`.
It serves only a `pt-PT -> pt-BR` request and never follows another model.
See [translate.md](translate.md) for its limits.

A repo whose *name* is a family, `opus-mt-itc-itc`, `opus-mt-mul-en`, is not
a pair at all and is not treated as one. `itc` is the Italic family, so no
caller can ask for it. An entry with `pair: ["itc", "itc"]` is an edge
that nobody can reach, and it gets no mandatory prefix token, because the
"base target differs from repo target" test cannot fire when both sides say
`itc`. These take the token path instead: the `>>xxx<<` keys in the export's own
`vocab.json` are the coverage, because a language with no token cannot be
selected whatever the card lists.

**Bilingual fine-tunes of multilingual bases.** A fine-tune keeps the whole
base tokenizer, so `special_tokens_map.json` still lists all 100 or 202
languages long after the weights stopped serving them. Those need a verified
entry in `BILINGUAL_FINETUNES` stating the pair in the model's own codes, and
are skipped with a recorded reason until someone adds one. The test is a
subset test, not a count: the entry may not claim a language its own Hub card
does not. A threshold cannot tell a narrow fine-tune from a general model —
`m2m100-418M-smugri` is a Finno-Ugric fine-tune declaring **eight** languages,
which walked past the old "three or fewer" rule and published a 104-language
claim including `th -> sw`. A model whose real set is narrower than its
tokenizer states it in `MULTILINGUAL_LANGUAGE_OVERRIDES`. `aina-es-oc` is one
of these: an NLLB-600M fine-tune whose tokenizer claims 202 languages and whose
weights do Spanish into Aranese, one way.

A fine-tune can also **add** a language, and where it puts the new token
matters. Counting the language block through `special_tokens_map.json` from
the first id after the SentencePiece table gets an appended token wrong.
`aina-es-oc` and `aina-translator-es-an` append `arn_Latn` and `arg_Latn`
after the base tokenizer's own `<mask>`, so a count puts each one on `<mask>`
itself and the model is told to answer in it: Aranese loses the verb of every
sentence, and Aragonese raises `IndexError: OUT_OF_RANGE` when it emits its own
token back. `tokenizer.json` states each id, so it is a side file for every
NLLB entry and is read instead of counted. An export that ships no
`tokenizer.json` uses the counted block, and a registered `added_tokens.json`
outranks both.

There is a third hand-maintained fix-up, `MARIAN_MULTILINGUAL_OVERRIDES`, for a
model whose own code collides with a different language's ISO tag —
`liv4ever-mt`'s `<2li>` means Livonian, not Limburgish. Left alone, the router
would offer that model for a language it has never seen.

---
[← Prev](speed.md) · [Home](index.md) · [Next →](licences.md)
