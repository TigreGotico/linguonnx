# Language identification
<!-- agent-hint
covers: language identification: the models, variety labels, BCP-47 mapping and input limits
source: linguonnx/detect/, linguonnx/model_index/lid.json, benchmarks/results.json
generated: no
verify: python scripts/check_docs.py docs/detect.md && pytest -q test/test_docs.py test/test_detect_docs_counts.py
see: language-tags.md
note: the first command downloads `glotlid-int8`
-->

`linguonnx.detect` answers one question: what language is this text in?

```python
from linguonnx import load_detector

det = load_detector()                 # glotlid-int8, the default
# load_detector("lid176-int8") for another model: openlid-int8,
# openlid-v2-int8, afrolid_1.5-int8

print(det.detect("Egun on, zer moduz?"))          # 'eu' — best-guess BCP-47 tag
print(det.detect_probs("Bon dia a tothom", 3))    # {'ca': 0.999, ...}
print(det.detect_raw("Bon dia a tothom"))         # ('cat_Latn', 0.999)
print(len(det.available_languages))               # 2097 — BCP-47 tags
print(det.loss)                                   # 'softmax'
```

`detect` and `detect_probs` give you BCP-47 tags, which is what the rest of a
voice stack wants. `detect_raw` gives you the model's own label untouched, for
when you need the exact variety and script the classifier chose.

## The models

| model_id | file | size | labels | precision | licence |
|---|---|---|---|---|---|
| `glotlid-int8` | `glotlid.int8.onnx` | 425 MB | 2102 | int8 | Apache-2.0 |
| `glotlid` | `glotlid.onnx` | 1.68 GB | 2102 | fp32 | Apache-2.0 |
| `lid176-int8` | `lid176.int8.onnx` | 33 MB | 176 | int8 | CC-BY-SA-3.0 |
| `lid176` | `lid176.onnx` | 131 MB | 176 | fp32 | CC-BY-SA-3.0 |
| `lid218e-int8` | `lid218e.int8.onnx` | 295 MB | 218 | int8 | CC-BY-NC-4.0 |
| `lid218e` | `lid218e.onnx` | 1.18 GB | 218 | fp32 | CC-BY-NC-4.0 |
| `openlid-int8` | `openlid.int8.onnx` | 310 MB | 201 | int8 | GPL-3.0 |
| `openlid` | `openlid.onnx` | 1.23 GB | 201 | fp32 | GPL-3.0 |
| `openlid-v2-int8` | `openlid-v2.int8.onnx` | 305 MB | 200 | int8 | GPL-3.0 |
| `openlid-v2` | `openlid-v2.onnx` | 1.22 GB | 200 | fp32 | GPL-3.0 |
| `afrolid_1.5-int8` | `model.int8.onnx` | 313 MB | 518 | int8 | Apache-2.0 |
| `afrolid_1.5` | `model.onnx` | 1.15 GB | 518 | fp32 | Apache-2.0 |

[**GlotLID**](https://huggingface.co/OpenVoiceOS-Model-Exports/glotlid-onnx) has 2102
language-script labels, by far the widest coverage, and is the default. It is
also Apache-2.0, which is the other reason it is the default.

[**lid.176**](https://huggingface.co/OpenVoiceOS-Model-Exports/lid176-onnx) is Meta's
original fastText identifier: 176 languages and only 33 MB in int8, so it is
the one to reach for on a small device. It is a 16-dimension model and leans
on diacritics to separate close Romance languages, so feed it properly
accented text or it will guess.

[**OpenLID**](https://huggingface.co/OpenVoiceOS-Model-Exports/openlid-onnx) and
[**OpenLID-v2**](https://huggingface.co/OpenVoiceOS-Model-Exports/openlid-v2-onnx) cover 201
and 200 curated FLORES-200 varieties, trained on audited data. Prefer v2
unless you need parity with the original OpenLID paper. Both are GPL-3.0.

[**AfroLID v1.5**](https://huggingface.co/OpenVoiceOS-Model-Exports/afrolid_1.5-onnx) is
UBC-NLP's identifier for 517 African languages and varieties, many of which
no other model here knows. It is a transformer, not a fastText model. See
[Transformer classifiers](#transformer-classifiers).

AfroLID labels every input with an African language, so give it text you
already know is African. English, French, Portuguese and Chinese sentences
come back as Wolof, Kinyarwanda or Oromo, sometimes with a probability over
0.9. Short Yoruba sentences can come back as Wolof or Fula with a low
probability. The original PyTorch model does the same.

### Precision

int8 is the default because the file is a quarter of the size of the fp32 one:
425 MB against 1.68 GB for GlotLID. Quantising a model can change its top-1
decision on some inputs, and a small model such as lid.176, with 16
dimensions, has the least room for it. Use `lid176` fp32 when 131 MB is
affordable.

AfroLID was compared with the original PyTorch model on 28 FLORES-200 devtest
sentences in 14 African languages, committed as
`test/data/afrolid_flores_reference.json`. The fp32 graph gives the same top-5
labels on all 28, with probabilities within 1e-3. The int8 graph keeps the
top-1 label on all 28.

## How a fastText model becomes an ONNX graph

Every model here except AfroLID is a fastText classifier. fastText's actual
math — averaging embedding rows, multiplying by the output matrix, softmax —
is representable as an ONNX graph, so that part runs as a normal ONNX
Runtime session:

```
input_ids: int64[num_features]  ->  probs: float32[num_labels]
```

What ONNX cannot do portably is fastText's *preprocessing*: tokenising text
and hashing character n-grams into `input_ids`. That half stays in Python, in
`linguonnx/detect/hashing.py`, vendored from the reference implementation
published alongside the ONNX weights. Every fastText model in the registry
uses the same hashing and differs only in the `nwords`/`minn`/`maxn`/`bucket` values
read from its `config.json`.

It is a straight port of fastText's `Dictionary` class, including the detail
that trips up most from-scratch reimplementations: fastText hashes each UTF-8
byte as a **signed** `int8`, so bytes `>= 0x80` are sign-extended before the
FNV-1a XOR. Every non-ASCII n-gram — which is to say every non-Latin-script
language — hashes to the wrong bucket if you "fix" that.

## Hierarchical softmax

lid.176 was trained with fastText's hierarchical softmax (`loss=hs`), and that
changes what the output matrix means. Under `hs` the rows are **not** per-label
scores. Each row is a binary classifier for one internal node of a Huffman tree
built over the label frequencies, and a label's probability is the product of
the sigmoid (or one minus the sigmoid) values along its root-to-leaf path.
Running the ordinary `MatMul -> Softmax` recipe on such a model produces
well-formed numbers and 0% agreement with fastText.

So the lid.176 ONNX graph ends in `Sigmoid` over the Huffman nodes, and
`linguonnx.detect.hs` walks the paths in Python. The tree is precomputed into
`hs_tree.json` at export time, and `build_tree()` reproduces the construction
from label counts.

Which path a model takes is decided by the `loss` field on its registry entry,
falling back to the `loss` in its own `config.json` and then to `softmax` —
never by the model's name. `det.loss` reports what was chosen.

## Transformer classifiers

AfroLID is an XLM-R encoder with a sequence-classification head, and its
registry entry names the `transformer-onnx` engine instead of
`fasttext-onnx`. `linguonnx.detect.transformer` tokenizes with the export's
own `tokenizer.json` through the `tokenizers` package, which needs the
`fast-tokenizers` extra:

```
pip install 'linguonnx[fast-tokenizers]'
```

The graph returns logits, and a softmax over them gives one probability per
`id2label` entry in the export's `config.json`. The API is the same as for
the fastText models. `detect_raw` returns the model's own label (`yor`), and
`detect` and `detect_probs` return BCP-47 tags (`yo`).

Leading and trailing whitespace is stripped before tokenizing. The
SentencePiece tokenizer AfroLID was trained with drops it, while the
`tokenizer.json` port turns a trailing space into a lone `▁` piece. Text
longer than the model's 512 positions raises `InputTooLongError`.

AfroLID's label `nan_lang` is not one of its 517 languages, and it does not
mean Min Nan Chinese (`nan`). It is reported as `und` (undetermined).

## Varieties, and collapsing them

GlotLID labels individual varieties rather than macrolanguages. There are 11
Arabic and 8 Chinese varieties in its label set, so casual Arabic comes back as
`ars` (Najdi) or `ajp-Arab` (South Levantine) rather than `ar`, and Chinese may
come back as `yue-Hani` (Cantonese).

This is useful on its own — it is free, text-side dialect identification. But
most callers want a tag they can act on: a TTS voice, a translation target.
Both are available:

```python
print(det.detect_raw("وش لونك يا خوي"))                      # ('ars_Arab', 1.0)
print(det.detect("وش لونك يا خوي"))                          # 'ars'
print(det.detect("وش لونك يا خوي", collapse_varieties=True)) # 'ar'
```

`collapse_varieties` keeps a script subtag when it still disambiguates, so
`yue-Hani` collapses to `zh-Hani` rather than to a bare `zh`. Chinese labels
distinguish `Hans`/`Hant`/`Hani` — simplified, traditional and script-neutral —
and text written only in characters the two scripts share resolves to
`zh-Hani`, which is the honest answer rather than a coin flip.

## Labels and BCP-47

GlotLID, OpenLID and OpenLID-v2 emit `iso3_Script` labels (`eng_Latn`,
`glg_Latn`, `zho_Hans`). lid.176 emits bare ISO codes with no script (`en`,
`gl`, `pt`). `linguonnx.detect.labels` maps both shapes to BCP-47.

`linguatag.standardize_lang` does most of the work. It changes ISO 639-3 to
639-1 where a two-letter code exists (`eng` → `en`) and repairs deprecated
codes (`iw` → `he`). Two more steps belong to the module:

- **Redundant scripts.** The module drops a script subtag when
  `linguatag.likely_script` gives the same script for the language (`eng_Latn`
  → `en`, `ast_Latn` → `ast`). It keeps one that is not the likely script
  (`srp_Latn` → `sr-Latn`). For a language with no known script, it drops
  `Latn` only. `_ALWAYS_KEEP_SCRIPT` holds the languages whose readers need
  the script kept even when it is the likely one: Serbian and Chinese.
  The likely script comes from CLDR, so a label in another script keeps it:
  CLDR gives Devanagari for Fiji Hindi, so `hif_Latn` is `hif-Latn`.
- **Macrolanguage varieties.** `arb`, `cmn` and `zho` always resolve to `ar`
  and `zh`, because GlotLID never emits a bare `ara` and downstream consumers
  expect the macrolanguage. Everything else is left alone unless you ask for
  `collapse_varieties`.

Because several raw labels can map onto the same BCP-47 tag,
`available_languages` is smaller than the label count: GlotLID's 2102 labels
yield 2097 distinct tags. `detect_probs` collapses duplicates the same way,
keeping the highest probability for a tag.

A label whose language subtag is not in the IANA registry, such as
`xyz_Latn`, comes out as is (`xyz`), with a warning on the logger. A code
that you can look up is better than a guess.

## Short text is unreliable

Accuracy depends strongly on how much text you give the model. GlotLID scores
character n-grams, so a handful of words carries little signal and closely
related languages collapse into each other. Galician shows this clearly:

| input | length | detected | confidence |
|---|---|---|---|
| `Bo día` | 6 | `pap` (Papiamento) | 0.77 |
| `Bo día, como estás?` | 19 | `es` | 0.53 |
| `Bo día, o meu nome é Xoán` | 25 | `gl` | 1.00 |
| `A lingua galega é unha lingua románica que se fala principalmente en Galicia.` | 77 | `gl` | 1.00 |

The first two are wrong, and the second is wrong *confidently enough to look
plausible* — Galician and Spanish share most of their character n-grams, so a
short greeting genuinely does not distinguish them. Around 25 characters the
model becomes reliable for this pair.

Two practical consequences:

- **Check the probability, not just the label.** A top-1 score near 0.5 on a
  short string means the model is guessing between neighbours. `detect_probs`
  shows you what it was choosing between.
- **Orthography matters.** Stripping diacritics costs accuracy: the same
  greeting written `bo dia, como estas?` is detected as Kimbundu. If your input
  is ASCII-folded or lowercased upstream, expect worse results, and prefer a
  language hint over detection where you have one.

This is a property of n-gram language identification rather than a defect in
this export — the same behaviour is present in the original fastText models.

## Input limits

Detection is cheap per character but not free: feature hashing is a
pure-Python loop that holds the GIL, and every token expands into character
n-grams that the ONNX graph then gathers embeddings for. A 200,000-character
string produces about 800,000 feature ids with GlotLID. At 256 floats each, the embedding
gather is about 820 MB of transient allocation. Behind an HTTP handler, one such request slows every
other request in the process.

Two bounds apply, and both **raise** rather than truncate. A truncated
detection returns a plausible answer computed from part of the input, which is
the hardest kind of wrong to notice.

| limit | default | environment variable |
|---|---|---|
| characters per call | 10,000 | `LINGUONNX_MAX_DETECT_CHARS` |
| whitespace tokens per call | 1,024 | `LINGUONNX_MAX_LINE_TOKENS` |

```python
from linguonnx.limits import InputTooLongError

huge_text = "a" * 200_000
try:
    det.detect(huge_text)
except InputTooLongError as err:
    print(err)   # input is 200000 characters, over the limit of 10000; ...
```

Both defaults sit far above what identification needs — accuracy saturates
after a few hundred characters (see above) — so raising them buys nothing
except exposure. Set them per process with the environment variables, or per
detector:

```python
from linguonnx.detect import LanguageDetector

det = LanguageDetector(max_chars=2_000, max_tokens=256)
```

The 1,024-token figure is fastText's own `MAX_LINE_SIZE`. Note that fastText
applies it only in the *unsupervised* `Dictionary::getLine` overload; the
supervised overload these LID models use reads the whole line. So this is a
linguonnx bound set at the reference's idea of a long line, not a parity fix,
and it is tunable for anyone who wants byte-for-byte fastText behaviour on
very long lines.

### Empty input

Text with no visible content raises `EmptyInputError`. `str.strip()` alone
does not catch this case: zero-width spaces, joiners, the BOM and the bidi
marks survive it, and text pasted out of HTML or a PDF carries them routinely.
Such a string reaches the graph as the single end-of-sentence feature and gets
a confident-looking label back.

```python
from linguonnx.limits import EmptyInputError

try:
    det.detect("​‍")   # zero-width space + zero-width joiner
except EmptyInputError as err:
    print(err)
```

---
[← Prev](install.md) · [Home](index.md) · [Next →](translate.md)
