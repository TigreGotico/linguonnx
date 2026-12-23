# Translation
<!-- agent-hint
covers: the translation API and how each architecture selects its target language
source: linguonnx/translate/
generated: no
verify: python scripts/check_docs.py docs/translate.md && pytest -q test/test_docs.py
see: routing.md
note: the first command downloads models
-->

`linguonnx.translate` runs encoder-decoder translation models on ONNX Runtime,
with numpy doing the generation loop. Nothing here imports torch.

```python
from linguonnx import load_translator

tx = load_translator()

print(tx.translate("bom dia, como estás?", src="pt", tgt="en"))
# 'Good morning, how are you?'
```

Models download on first use and cache under
`~/.cache/linguonnx/models/<model_id>/`. Sessions are built lazily, so building
a translator over the whole registry costs nothing but parsing one JSON file —
only the models a hop actually needs are ever fetched.

## The API

<!-- doc-check: norun a signature summary, not a program -->
```python
tx.translate(text, src="pt", tgt="en")                  # -> str
tx.translate(text, src="pt", tgt="en", return_route=True)  # -> (str, Route)
tx.translate(text, model="opus-mt-pt-en-int8")          # pin one model
tx.translate(text, route=some_route)                    # run a route verbatim

tx.route("pt", "en")            # decide, translate nothing
tx.routes("pt", "en")           # every viable route, ranked
tx.can_translate("pt", "en")    # bool
tx.available_languages          # every tag reachable in the graph
tx.models                       # the registry entries in play
```

`route()` and `routes()` never load a model. They read the registry, so
inspecting coverage across hundreds of language pairs is free. See
[routing.md](routing.md).

There are three ways to say *how* a translation should happen, in order of
precedence. `model=` pins one registry model and skips routing entirely.
`route=` runs a `Route` you built or picked yourself, even when it is not the
top-ranked one. `src=`/`tgt=` is the normal path: score the candidates and take
the winner. Give none of them and you get a `ValueError` rather than a guess.

## Building the translator

```python
from linguonnx.translate import GenerationConfig

tx = load_translator(
    precision="int8",              # "fp32", or None for both
    prefer="fewest_hops",          # or "dedicated"
    max_hops=2,
    include_noncommercial=False,
    generation=GenerationConfig(num_beams=4, max_new_tokens=128),
)
```

`precision="int8"` is the default because of the file size. For the 225 models
that ship in both precisions, the int8 files are 1.3 to 4.0 times smaller than
the fp32 files, and the median is 3.9 times. For example, `opus-mt-en-es` is
672 MB in fp32 and 172 MB in int8. Smaller files download faster and use less
disk space.

int8 is not faster. On the x86 laptop of [speed.md](speed.md), fp32 has the
lower median time per sentence for each of the five measured pairs, with one
beam and with four. That page does not measure ARM boards, so it says nothing
about them. For speed, pass `precision="fp32"` and `GenerationConfig(num_beams=1)`:

```python
tx = load_translator(precision="fp32",
                     generation=GenerationConfig(num_beams=1))
```

Check the route with `tx.route(src, tgt)` before you pass `"fp32"`, because
fp32 can select another model than int8. For en→pt it selects
`nos-coda_iacobus-en-pt` (919 MB, needs the `opennmt` extra), or
`opus-mt-en-pt` (1748 MB) without that extra. [speed.md](speed.md) does not
measure `opus-mt-en-pt`. For a language that only a multilingual model serves,
the fp32 file can be over 4 GB: en→sw uses `m2m100-418M` (4759 MB) in fp32 and
`m2m100-418M-int8` (1207 MB) in int8.

Pass `None` to let both precisions into the graph. Under the default policy,
the router ranks the routes by flagged hops, hop count, unproven hops,
multilingual hops, non-specialist hops, licence tier and total size, in that
order. [routing.md](routing.md#cost-ordering) explains each term. Total size
decides only between routes that tie on the six earlier terms.

`models=["opus-mt-pt-en-int8", ...]` restricts the graph to exactly those
registry ids and overrides every filter, which is the right tool for a
deployment that ships a fixed set of weights. An unknown id raises `ValueError`
listing what it did not recognise, at construction time rather than on the
first translation.

### Loader options

Each keyword of `load_translator` has one row. [routing.md](routing.md) and
[models.md](models.md) explain the routing and memory options in full.

| Option | Default | Effect |
|---|---|---|
| `models` | `None` | Exact registry ids to route over. Overrides every filter and the library size cap. |
| `model` | `None` | One registry id. Short for `models=[model]`. |
| `prefer` | `"fewest_hops"` | Route policy: `"fewest_hops"` or `"dedicated"`. |
| `max_hops` | `2` | Most models on one route. `1` allows direct models only. |
| `precision` | `"int8"` | `"int8"`, `"fp32"`, or `None` for both. |
| `include_noncommercial` | `False` | Add the CC-BY-NC models, NLLB-200 among them. |
| `exclude_flagged` | `False` | Drop each model that the quality data flags. An unmeasured model stays. |
| `min_chrf` | `None` | Drop each model measured below this chrF. An unmeasured model stays. |
| `pivot_preference` | `es, en, fr, de, ru, zh, ar` | Pivot languages, in order of preference. |
| `pivot_ranking` | `"auto"` | `"phonological"`, `"table"`, or `"auto"`: phonological when `orthography2ipa` is installed. |
| `max_model_mb` | from `LINGUONNX_MAX_MODEL_MB` | Largest model a route may use, in MB. `None` sets no cap. |
| `count_cached_as_free` | `not oversize_fallback` | A cached model is exempt from `max_model_mb`. |
| `oversize_fallback` | on under the library cap | A pair that no model under the cap serves uses the smallest oversized model that does. |
| `generation` | `None` | A `GenerationConfig` for every hop. `None` is `GenerationConfig()`. |
| `model_cache_size` | `4` | Loaded models kept in memory. A full cache drops the model that has gone unused longest. |
| `max_loaded_mb` | `None` | Size budget of the loaded-model cache, in MB. |
| `max_concurrent_translations` | `None` | Translations that run at once. The one bound on peak memory. |
| `fetch_on_demand` | `True` | `False` routes over cached models only and never downloads. |
| `providers` | `None` | ONNX Runtime execution providers. `None` reads `LINGUONNX_ONNX_PROVIDERS`, then detects. |
| `threads` | `None` | Intra-op threads of each ONNX Runtime session. `None` reads `LINGUONNX_THREADS`. When neither is set, ONNX Runtime picks the count. |

## Generation

Greedy and beam search are both implemented over the raw graphs.

```python
from linguonnx.translate import GenerationConfig

tx = load_translator(generation=GenerationConfig(num_beams=4, max_new_tokens=128))   # the defaults
tx.translate("bom dia", src="pt", tgt="en", num_beams=1)   # greedy; speed.md gives the time per beam count
```

`GenerationConfig` holds the decode settings:

| Field | Default | Effect |
|---|---|---|
| `num_beams` | `4` | Beam width. `1` is greedy. |
| `max_new_tokens` | `128` | Output token cap per hop. |
| `length_penalty` | `1.0` | Exponent of the beam length normaliser. |
| `no_repeat_ngram_size` | `0` | Ban a repeat of an n-gram of this size. `0` is off. |

The `load_translator` keywords `num_beams`, `max_new_tokens`, `length_penalty`,
`no_repeat_ngram_size` and `max_routes` are deprecated. They still work and
emit a `DeprecationWarning`. Use `generation=` for the decode settings and
`routes(limit=...)` for the route count.

`no_repeat_ngram_size` is off by default and available as a loop guard.
`length_penalty` and `early_stopping` behave as they do in `transformers`.

**It stays off by default**, for two reasons. `transformers` defaults it to 0
and every parity and chrF number in this registry was measured against it at
0, so turning it on globally would silently re-score every model against
numbers taken under different settings. And where it helps most (the weakest
fine-tunes, which loop a phrase until the token budget runs out), it does not
make the output correct. It replaces a repetitive wrong answer with a
non-repetitive wrong answer of the same chrF. A visible loop is a more honest
signal than a fluent hallucination. Set it per call when you would rather
have the latter:

<!-- doc-check: skip needs a 1.2 GB m2m100 fine-tune download -->
```python
from linguonnx.translate import GenerationConfig

tx.translate(text, src="mos", tgt="fr",
             config=GenerationConfig(no_repeat_ngram_size=3))
```

Beam search reorders the KV cache by parent-beam index at every step, which is
the one genuinely fiddly part of the loop, and is tested against an independent
numpy beam search over a toy ONNX graph.

The cache is wired **by name**: every `past_key_values.<i>.<attn>.<kv>` input
is matched to the graph output of the same name with `past_key_values` swapped
for `present`. Nothing assumes a layer count, a head layout, or that the two
decoder graphs order their tensors the same way. A graph with a naming scheme
this does not cover raises at load time rather than producing silent garbage.

## Selecting the target language, per architecture

This is the part that fails **silently**. Get it wrong and the model does not
raise: it returns fluent, well-formed text in the wrong language. Each
architecture chooses its target differently, and there is no shared mechanism
to fall back on.

| arch | how the target is chosen |
|---|---|
| `marian` | Nothing to choose for a dedicated pair — the model **is** the pair. A *multilingual* Marian export prepends a `<2xx>` token to the input, built from `target_token_template` in the registry entry. |
| `m2m100` | Source language is the first token of the *input*; target is forced as the decoder's first generated token, `forced_bos_token_id = lang_id(tgt)`. Codes are plain `en`, `pt`, `gl`. |
| `nllb` | The same forced-decoder mechanism, but the codes are FLORES-200 (`por_Latn`), so language and script are chosen together. |
| `mbart` | Source language is the *last* token of the input, after `</s>`; target is the decoder's *start* token, `decoder_start_token_id = lang_id(tgt)`, not a forced generated token. Codes are mBART's own (`vi_VN`, `en_XX`), mapped from BCP-47 by the entry's `native_codes`. |
| `madlad` (T5) | A `<2xx>` piece prepended to the input text, exactly like any other SentencePiece piece — not a forced decoder id. The `<2xx>` spelling belongs to the architecture, not to one export, so the pipeline supplies it and a registry entry cannot switch it off. Encoding without it raises. |
| `t5-prefix` (T5/UMT5) | A natural-language instruction prepended to the input — "Translate Akkadian cuneiform to English" — not a code and not a forced decoder id. The wording differs per direction and is prose on the model card, so each direction's exact string is stored in the entry's `prefix_templates` rather than built from a template. A direction with no registered instruction raises; the model would otherwise answer it fluently, in a direction of its own choosing. The vocabulary comes from a SentencePiece model plus its added tokens, or from a `tokenizer.json` read with linguonnx's own Unigram implementation. |
| `indictrans2` | AI4Bharat's `IndicProcessor` pipeline, then a `<src_tag> <tgt_tag>` prefix on the input. Needs the `indic` extra; see below. |
| `opennmt-bpe` | Nothing to choose — the model is the pair. The work is Moses tokenisation plus `subword-nmt` BPE over OpenNMT's concatenated source/target vocabulary. Needs the `opennmt` extra; see below. |
| `causal-lm` | A decoder-only model (Projecte AINA's Plume) with no encoder. The entry's `prompt_template` is the prompt quoted from the model card, `<s> [{src}] {text} \n[{tgt}]`, filled with the model's own codes (`cat_Latn`). The prompt runs through the one graph with an empty key/value cache, then greedy or beam search continues one token at a time, and only the generated tokens are decoded. The newline marks the target tag, so each line of the input is translated alone. Needs the `fast-tokenizers` extra. |
| `rules` | Nothing to choose — the model is the pair. The entry's `callable` names a Python function that translates one line. Needs the extra the entry names; see below. |

`linguonnx` handles the implemented architectures behind one call and converts
BCP-47 to whatever codes the model wants, so `tgt="pt"` means Portuguese
whichever model serves the hop. The per-architecture tests assert that changing
the target actually changes the output language, because nothing else would
catch a regression here.

### Marian group models

Some opus-mt repos are exports of *group* models rather than single pairs. A
repo named `opus-mt-en-pl-onnx` is an export of `opus-mt-en-sla`, which serves
several Slavic languages from one decoder and needs a `>>pol<<` prefix token on
the input. Without the token the model picks a Slavic language on its own and
you get Czech, fluently, with nothing raised.

The registry records the `target_token` the export was verified against, and
`TranslationModel.translate` applies it automatically. You can override it per
call with `target_token=`, which is worth knowing about if you pin such a model
directly.

An entry can also carry `regional_target_tokens`, a map from a region tag to a
token. A request for that region selects the regional token on the last hop;
every other tag of the language keeps `target_token`. A group model, which
builds its token from `target_token_template`, uses the code that its
`native_codes` table gives for the region. A model with neither writes its one
variety of the language.

```python
t = load_translator()
t.target_token("opus-mt-en-pt-int8", "pt-BR")  # '>>pob<<'
t.target_token("opus-mt-en-pt-int8", "pt-PT")  # '>>por<<'
t.target_token("opus-mt-tc-big-itc-itc-int8", "pt-BR")  # '>>pob<<'
```

A model pinned with `model=` accepts the same region tags:
`translate(text, src="it", tgt="pt-BR", model="opus-mt-tc-big-itc-itc-int8")`
runs the hop `it` to `pt` with `>>pob<<`.

The token for a region does not guarantee the variety of that region. For
`opus-mt-en-pt-int8`, measured on 30 marker sentences
([results](../benchmarks/pt_variant/models.tsv)):

| Target | Token | Brazilian markers | European markers | Neither |
|---|---|---|---|---|
| `pt-BR` | `>>pob<<` | 24 | 0 | 6 |
| `pt-PT` | `>>por<<` | 14 | 10 | 6 |

The `pt-PT` output keeps European nouns but uses Brazilian grammar and many
Brazilian words. `nos-coda_iacobus-en-pt-int8` and `m2m100-418M-int8` also give
no European Portuguese, so none of the three measured models gives it.
`nllb-600M-int8` and the fp32 twins `opus-mt-en-pt` and `nos-coda_iacobus-en-pt`
are not measured.

The `rules` extra adds a converter for words, spelling and grammar as the last hop of a `pt-PT` request:

```python
t.route("en", "pt-PT").model_ids  # ('opus-mt-en-pt-int8', 'desacordo-pt-PT')
```

It raises the European markers of that measurement from 10 to 24 of 30. It
changes *haver* with a participle to *ter*, and *estar* with a gerund to
*estar a* with an infinitive. See [models.md](models.md#two-things-the-script-refuses-to-guess) for the
numbers. The converter is not a translation hop: the router finds the best
route to `pt` under `max_hops` and adds the converter after it. Without the
extra, the request gets that route alone.

The rule translators `pt2mirandese` and `pt2barranquenho` read European
Portuguese. Their registry entries state this as `"source_variety": "pt-PT"`.

A route that ends in one of them gets `desacordo-pt-PT` in front of it, unless
the source is `pt-PT`. A bare `pt` source also gets the converter, because the
converter keeps European text as it is. The converter is not in the hop count:

```python
t.route("en", "mwl").model_ids     # ('opus-mt-en-pt-int8', 'desacordo-pt-PT', 'pt2mirandese')
t.route("pt-BR", "mwl").model_ids  # ('desacordo-pt-PT', 'pt2mirandese')
t.route("pt", "mwl").model_ids     # ('desacordo-pt-PT', 'pt2mirandese')
t.route("pt-PT", "mwl").model_ids  # ('pt2mirandese',)
t.translate("Perdi o ônibus e o celular.", "pt-BR", "mwl")
# 'Perdi la carreira i l telemoble.'
```

Without the extra, or with `model=` or `models=` that do not name the
converter, the route has no converter.

The other direction, `pt-PT -> pt-BR`, has its own entry,
`desacordo-pt-BR`. It runs only for that exact request and never follows
another model, so `en -> pt-BR` keeps the `>>pob<<` token of
`opus-mt-en-pt-int8` and no converter:

```python
t.route("pt-PT", "pt-BR").model_ids  # ('desacordo-pt-BR',)
t.translate("Perdi o autocarro.", "pt-PT", "pt-BR")  # 'Perdi o ônibus.'
```

Without the extra, `pt-PT -> pt-BR` raises `NoRouteError` and the message
names `linguonnx[rules]`. Known limits
of `desacordo-pt-BR`:

- It is not the inverse of `desacordo-pt-PT`. Some pairs convert in one
  direction only: "sorvete" becomes "gelado" for `pt-PT`, but "gelado" stays
  for `pt-BR`.
- A word with two senses takes its default sense when no cue word is in the
  sentence: "O rato fugiu." stays, and "Clica no rato do computador." becomes
  "Clica no mouse do computador.".
- An adjective after a converted noun keeps the old gender: "Um ecrã gelado."
  becomes "Uma tela gelado.".

The mirror case is harmless: `opus-mt-pt-en-onnx` is an export of
`opus-mt-ROMANCE-en`, multi-*source*. The source language is inferred from the
text, so `pt -> en` still holds without any token.

## Architectures with their own preprocessing

Two architectures do not translate raw text. They expect the text their
training pipeline produced, and the work on the way out is the exact inverse of
the work on the way in. Both live in `linguonnx/translate/preprocess.py`, one
`Pipeline` subclass each, so that the two halves are written next to each other
and cannot drift apart.

Neither is installed by default. The runtime dependencies of `linguonnx` are
the ones that `pyproject.toml` lists, and they do not include these. The extras add the tokenisation these two need.
When an extra is missing, its models are left out of routing, and a call
pinned to one with `model=` raises `NoRouteError` naming the extra. It never
falls back to a simpler tokenisation, because a wrong tokenisation does not
fail: it translates fluently into the wrong words.

### IndicTrans2

```bash
pip install 'linguonnx[indic]'
```

On the way in:

1. punctuation normalisation;
2. Devanagari, Bengali, Tamil, Perso-Arabic and the other native digits folded
   to ASCII;
3. URLs, emails, numerals and `@handles` replaced by `<ID1>`-style
   placeholders, so the model moves an opaque token instead of trying to
   translate a URL;
4. Moses tokenisation for English, IndicNLP tokenisation for everything else;
5. **transliteration into Devanagari** for every Indic script except
   Perso-Arabic, Ol Chiki, Meetei Mayek and Latin, because the model's shared
   vocabulary is written in Devanagari;
6. the `<src_tag> <tgt_tag> ` prefix — FLORES-style tags such as `hin_Deva` or
   `tam_Taml`, which is what selects the pair.

On the way out, all of that in reverse: script fix-ups for Perso-Arabic and
Oriya, placeholders restored, **transliteration back into the target script**,
then detokenisation.

Step 5 and its inverse are the reason this is not optional work. Skip the
transliteration back and a `tam_Taml` request returns fluent Tamil spelled in
Devanagari. It is correct text in the wrong script, and nothing raises.

The processing code is vendored from AI4Bharat's
[`IndicTransToolkit`](https://github.com/VarunGumma/IndicTransToolkit) rather
than depended on, because that package declares `transformers` as a hard
dependency and `linguonnx` keeps `transformers` out of the runtime. It is a
copy, not a reimplementation: see
[`_indic_processor.py`](../linguonnx/translate/_indic_processor.py) and
[licences.md](licences.md).

**These models accept at most 256 source tokens.** The export bakes in a
256-row sinusoidal position table, so a longer input cannot be embedded at all.
`translate()` raises `InputTooLongError` before anything reaches ONNX Runtime;
split the text into sentences and translate them one at a time.

### OpenNMT-BPE (Proxecto Nós `nos-coda_iacobus-*`)

```bash
pip install 'linguonnx[opennmt]'
```

In: Moses-tokenise with the source language's rules, apply the `*_35k.code` /
`source.bpe` merges shipped in the model repo **constrained by the export's own
source vocabulary**, look the pieces up in that vocabulary, and add
`source_offset`. OpenNMT-py keeps separate source and target vocabularies. The
export concatenates them as `[target | source]`, so encoder input ids carry
that offset and decoder output ids do not. No `</s>` is appended to the source,
because OpenNMT-py does not append one.

The vocabulary constraint is `subword-nmt`'s `--vocabulary`, and it is not
optional. The merge table says *how* to join characters. The vocabulary says
*how far*. Given the vocabulary, `apply_bpe` re-splits any segment the
vocabulary does not contain until every piece has an embedding. Given none, it
applies every merge that fits and hands back a segment the model has never
seen, which becomes `<unk>` on the encoder input, for a word the model knows
perfectly well. On `nos-mt-es-arg`, *duerme* merged to `duer@@ me` and `duer@@`
is not in that export's source vocabulary, while `du@@ er@@ me` is. The model
was handed `Lo <unk> <unk> me` and answered accordingly.

The constraint only ever *adds* splits. Segmenting 409,408 words across the
thirteen models: for each, every whole word named by any export with the same
source language, so the pool is not biased towards words a given model already
holds. It repaired 56,869 and changed **zero** words that were already
segmenting into in-vocabulary pieces. Eleven of the thirteen repair something;
`nos-mt-es-arg` repairs 6,852 and `nos-coda_iacobus-en-es` 13,519, while
`nos-mt-gl-en` and `nos-mt-gl-es` need nothing.

Out: map through the target vocabulary, strip the `@@` merge markers, Moses-
detokenise. The markers are removed with the upstream `sed 's/@\s*//g'` rule,
not `replace("@@ ", "")`: the two differ on a word-final `@@` before
punctuation, where the naive form glues two words together.

**`<unk>` is kept in the output.** Upstream `onmt_translate` hides it with
`-replace_unk`, which copies the aligned source word using the decoder's
cross-attention weights. Those weights are not outputs of the exported graph,
so the substitution cannot be reproduced, and inventing a replacement would be
a guess presented as a translation. A visible `<unk>` says where the model
failed. The original `onmt_translate` emits one in the same places.

That is true of the **target** side only. A `<unk>` on the *source* side is
always a linguonnx bug, and is asserted against per model: see
`TestEveryOpenNmtExportSegmentsIntoItsOwnVocabulary` in
`test/test_translate_preprocess.py`.

**It is not a vocabulary gap**, and enlarging a vocabulary would not fix it.
The model ranks `<unk>` above a spelling it holds. Translating *ladra* on
`nos-coda_iacobus-es-pt`, the decoder scores:

```
<unk>     7.93
ladr@@    6.43     <- in the target vocabulary
lad@@     5.71     <- also in the target vocabulary
```

and the *next* step emits `ra`, so the model had `ladr@@ a` available and
chose `<unk>` for the first piece. OpenNMT-py replaces rare target words with
`<unk>` during training, so the model learned to emit it; `-replace_unk` is
what puts the word back at inference, and it cannot run here.

The `nos-coda_iacobus-*` family does this more than any other in the registry:
a 5-sentence spot check counted 8 for `en-es`, 6 for `en-pt`, 2 for `es-gl`
and `es-pt`, 1 for `en-gl` and 0 for `pt-gl`, against 0 for every `nos-mt-*`
model on the same sentences. Prefer `nos-mt-*` where the pair exists.

### Verified against the reference implementations

Ten sentences per model, beam 4, exact string match:

| model | reference | match |
|---|---|---|
| `indictrans2-en-indic-dist-200M` | `IndicProcessor` + `transformers` 4.44.2 | 10/10 |
| `indictrans2-indic-en-dist-200M` | as above | 10/10 |
| `indictrans2-indic-indic-dist-320M` | as above | 10/10 |
| `nos-coda_iacobus-en-gl` | the Moses+BPE recipe on the same graph | 10/10 |
| `nos-coda_iacobus-en-es` | as above | 10/10 |
| `nos-coda_iacobus-en-pt` | as above | 10/10 |
| `nos-coda_iacobus-es-gl` | as above | 10/10 |
| `nos-coda_iacobus-es-pt` | as above | 10/10 |
| `nos-coda_iacobus-pt-gl` | as above | 10/10 |

The IndicTrans2 runs cover Hindi, Tamil, Bengali, Marathi and Malayalam, and
include Indic→Indic pairs, which is what proves the transliteration round-trip
rather than assuming it.

### An architecture that cannot run

Nothing in the registry is in this state today, but the mechanism stays. An
entry can carry `"runnable": false` with an `unrunnable_reason`, and the router
honours it: the model is excluded from `route()`, `routes()`, `can_translate()`
and `available_languages`, while remaining listed, licensed and sized. Listing
a model while routing through it would put the failure in the worst possible
place: `can_translate()` answering `True`, then a raise from the call the
caller made on the strength of that answer. `NoRouteError` names such a model
when it is the only cover for a pair. See
[routing.md](routing.md#coverage-and-runnability-are-separate).

### Rule-based models

A `rules` entry has no ONNX graph. `TranslationModel.translate` imports the
function that the entry's `callable` names and gives it each line of the input
in turn. The line breaks stay as they are. Four such models come from the
`rules` extra: `pt2barranquenho` translates Portuguese into Barranquenho,
`ext-PT-x-barranco`, `pt2mirandese` translates Portuguese into Mirandese,
`mwl`, `desacordo-pt-PT` converts the words of Portuguese text to European
Portuguese, `pt-PT`, and `desacordo-pt-BR` converts the words of `pt-PT` text
to Brazilian Portuguese, `pt-BR`.

```python
from linguonnx import load_translator

tx = load_translator()
text, route = tx.translate("Eu gosto muito de ti.", src="pt-PT",
                           tgt="ext-PT-x-barranco", return_route=True)
print(text)              # 'Eu gohtu muntu de ti.'
print(route.model_ids)   # ('pt2barranquenho',)
```

When the package is not installed, the router does not route through the
entry, and `NoRouteError` names the extra. A caller who pins the model with
`model="pt2barranquenho"` gets the same error from `translate()`. See
[models.md](models.md#rule-based-models).

## When there is no route

`route()` and `translate()` raise `NoRouteError` (a `LookupError` subclass)
when nothing within `max_hops` connects the pair. The message says what was
tried, and says so specifically when the licence filter is the only thing in
the way:

```python
from linguonnx.translate import NoRouteError

try:
    tx.route("pt", "kea")           # Kabuverdianu
except NoRouteError as err:
    print(err)
# no route from 'pt' to 'kea' within 2 hop(s) -- excluded non-commercial ...
# model(s) cover this pair: nllb-600M-int8; pass include_noncommercial=True
```

The message names the filter that dropped each model and the way out:
`include_noncommercial=`, `precision=`, `exclude_flagged=`, `min_chrf=` or a
`models=` list.

See [licences.md](licences.md) for why that model is out of the default graph.

When no model names a language, the message can name a related language that
a model does name. The rows are in `RELATED_LANGUAGES`
(`linguonnx/translate/graph.py`), and a member of a macrolanguage reads the row
of its macrolanguage.
Marwari (`mwr`) has no model, and its group holds Rajasthani (`raj`):

```python
try:
    tx.route("en", "mwr")
except NoRouteError as err:
    print(err)
# no route from 'en' to 'mwr' within 2 hop(s) -- no model names 'mwr'; the same language group has 'raj'
```

The hint does not route the request to that language. A caller who accepts
the related language asks for it by its own tag.

Asking to translate a language into itself also raises, rather than returning
the input unchanged, because a caller who does that usually has a bug upstream
in their language detection.

## Input limits and generation bounds

The source text is bounded before it reaches the encoder. Self-attention is
quadratic in the source length, and beam search then re-gathers the whole
cross-attention cache once per generated token: around 0.4 MB per source
token for M2M100-418M at 4 beams, so a 1,000-token input moves over a gigabyte
per token produced. Past the model's positional table the output is not a
translation anyway.

| limit | default | environment variable |
|---|---|---|
| encoder input tokens | 1,024 | `LINGUONNX_MAX_ENCODER_TOKENS` |
| `num_beams` | 32 | `LINGUONNX_MAX_NUM_BEAMS` |

1,024 is the largest positional table among the registered architectures
(M2M100); Marian stops at 512. Crossing the bound raises
`linguonnx.limits.InputTooLongError`: split long text into sentences or
paragraphs and translate them one at a time.

`GenerationConfig` validates its values on construction, which is the boundary
`Translator(...)` and `load_translator(...)` pass through:

- `num_beams`: positive int, at most 32. Beams past the number of finite
  candidates are padded with PAD tokens and add nothing, but each is still a
  full row of the attention cache, re-gathered every step.
- `max_new_tokens`: positive int.
- `length_penalty`: between `0.0` and `10.0`. Beam scores are log
  probabilities, so they are negative and divided by
  `length ** length_penalty`. A negative exponent rewards longer sequences and
  can rank a PAD-padded beam first.
- `no_repeat_ngram_size`: `0` (off) or `2` and above. **`1` is rejected**: in
  this loop the n-gram prefix is empty, so every token ever emitted would be
  banned from recurring and the output collapses, while in `transformers` the
  same setting silently does nothing because its lookup key is the whole
  sequence. Neither reading is useful, so it raises.

### Long input

`translate()` gives a model one sentence at a time, because these models end
the sequence early when they receive more. It cuts the text into lines, cuts
each line into sentences, and joins the results.

Line breaks and blank lines stay where they are. Sentences keep the whitespace
that separated them in the source. A target written in Japanese, Chinese or
Thai takes no space between sentences. A source with no space between
sentences, such as Chinese, takes one space in any other target.

A sentence ends at `.`, `!`, `?`, `…`, `؟`, `۔`, `।` or `॥` before whitespace,
and at `。`, `！`, `？` or `｡` with or without it. `e.g.`, `Dr.` and a list number
such as `1.` do not end a sentence. Text with no stop is one sentence, and one
sentence that reaches `max_new_tokens` raises an error.

Text with nothing visible, such as only zero-width characters, gives `""`.

### Decode failure is not empty output

`translate()` returns `""` for empty input. Generation therefore never returns
an empty sequence to mean failure: if beam search finishes no hypothesis and
every beam collapses, or greedy decoding ends before emitting a token, the
decoder raises `linguonnx.limits.DecodeError`. A caller can tell "nothing to
translate" from "this model could not produce anything for that input".

Output that stops at the budget is a failure too. When generation reaches
`max_new_tokens` before the model ends the sequence, the decoder raises
`linguonnx.limits.OutputTruncatedError`, a subclass of `DecodeError`. Its
`tokens` attribute holds the ids generated up to the cap. Split the input or
raise `max_new_tokens`. The end-of-sequence token counts against the budget,
as it does in `transformers`. Beam search raises when the best-scoring
hypothesis has not ended, even if a lower-scoring one has: on long input a
finished hypothesis is often a short one that stopped early.

A model can loop: it repeats a short cycle of tokens until the cap. When the
caller sets no `no_repeat_ngram_size`, `translate()` therefore decodes a
sentence that reaches the cap one more time with `no_repeat_ngram_size=3`.
The error comes only when that second pass reaches the cap too. A caller that
sets `no_repeat_ngram_size` gets no second pass.

---
[← Prev](detect.md) · [Home](index.md) · [Next →](routing.md)
