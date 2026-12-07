#!/usr/bin/env python3
"""Regenerate ``linguonnx/model_index/*.json`` from the HuggingFace API.

The registries are **generated**, not hand-maintained. Exports land in the
``Linguonnx`` org faster than a human can copy file lists into JSON, and a
stale registry is not a cosmetic problem: a missing entry means a language pair
silently routes the long way round, and a *wrong* entry means the router picks
a model that cannot do the pair and returns fluent text in the wrong language.

Run it::

    python scripts/sync_registry.py            # rewrite the JSON in place
    python scripts/sync_registry.py --check    # exit 1 if the committed JSON drifted

Generated, but not the only author
----------------------------------

The registry also holds facts a crawl cannot produce: a ``quality`` block of
chrF numbers measured against a FLORES-200/MAFAND reference, ``notes``
caveats found by reading real output, and ``language_flags`` naming a single
language a model advertises and cannot actually write. So the merge is a positive rule - this
script owns :data:`GENERATED_KEYS` and may overwrite or remove those; every
other field in a committed entry survives untouched, and
:data:`HUMAN_OWNED_KEYS` survive even against a competing generated value.
Disagreements are printed rather than applied, and a run that would destroy
curated content refuses to write. See :func:`merge_preserving`.

What is derived from where
--------------------------

Everything that can be read off the Hub is read off the Hub:

``arch``
    ``config.model_type`` from the repo's own config. ``marian`` is Marian.
    Otherwise the tokenizer decides: a repo with ``vocab.json`` reads ids
    straight out of it (M2M100), a repo without one uses fairseq's
    ``id = sp_id + 1`` convention (NLLB). This is a file-level fact, not a
    guess from the repo name.
``license``
    ``cardData.license`` when the card has YAML front matter. Most opus-mt
    exports do not, so the fallback is the ``**License:** ...`` line the export
    script writes into the README body. There is no third fallback: a repo
    whose licence cannot be read is skipped, because "probably Apache" is not
    a licence claim this library is willing to publish.
``languages`` (multilingual models)
    ``additional_special_tokens`` in ``special_tokens_map.json`` - the model's
    own tokenizer metadata. Never a list typed out here.
``pair`` (bilingual models)
    The repo name, **cross-checked against the base model named in the card**.
    See :func:`_marian_pair` - this is where the sharp edges are.
``size_mb``
    Summed blob sizes of the files the entry actually references. Not the
    repo total: the repos carry a ``decoder_model_merged.onnx`` that linguonnx
    never downloads.

Sharp edges, and why the base-model cross-check exists
------------------------------------------------------

A repo called ``opus-mt-en-pl-onnx`` is not necessarily an export of
``Helsinki-NLP/opus-mt-en-pl``. Several are exports of *group* models:

- ``opus-mt-pt-en-onnx`` is ``opus-mt-ROMANCE-en`` - multi-*source*. Harmless:
  the source language is inferred from the text, so ``pt -> en`` still holds.
- ``opus-mt-en-pl-onnx`` is ``opus-mt-en-sla`` - multi-*target*. **Not**
  harmless: without a ``>>pol<<`` prefix token on the input the model picks a
  Slavic language on its own and you get Czech. The token is recorded as
  ``target_token`` and applied automatically by ``TranslationModel.translate``.
- ``opus-mt-en-pt``/``en-tr``/``en-ko`` are ``tc-big`` variants - a bigger
  model for the same pair, and a different licence (cc-by-4.0, not apache-2.0).

So: when the base model's target segment differs from the repo's target, a
target token is **required**. If the README does not show one, the entry is
skipped rather than published with a coverage claim that cannot be honoured.

A repo whose *name* spells a side with a language family - ``opus-mt-itc-itc``,
``opus-mt-mul-en``, ``opus-mt-sla-en`` - has no pair at all. ``itc`` is the
Italic family, not a language, so nobody can ask for it; minting
``pair: ["itc", "itc"]`` published 645 MB of a working Romance model as an
edge no caller could reach, with the mandatory prefix token missing because
the "base target differs from repo target" test cannot fire when both sides
say ``itc``. Those repos take the ``>>xxx<<`` path instead: coverage and
target token both read out of the export's own ``vocab.json``. See
:func:`_marian_group_languages`.

What is *not* written
---------------------

Every repo this script refuses is recorded in ``model_index/skipped.json``,
next to the registries. A skip used to be a line on stderr and nothing else,
which is how 43 published models stayed invisible: ``--check`` diffs the
committed JSON against a fresh one, and a repo that fails extraction on every
run is missing from both sides of that diff every time. Committed, a dropped
model becomes a reviewable diff.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import http.client
from pathlib import Path
from typing import (Dict, FrozenSet, Iterable, List, Optional, Sequence,
                    Tuple)

HF_API = "/api/models"
HF_RAW = "/{repo}/raw/{rev}/{path}"
AUTHOR = "Linguonnx"

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = REPO_ROOT / "linguonnx" / "model_index"

#: Repo name -> registry model id, where stripping ``-onnx`` gives the wrong
#: answer. Kept short on purpose; anything not listed uses the derived id.
MODEL_ID_OVERRIDES: Dict[str, str] = {
    "nllb-200-distilled-600M-onnx": "nllb-600M",
    "aina-translator-es-oc-onnx": "aina-es-oc",
}

#: Bilingual fine-tunes of a multilingual base, where the language codes the
#: model expects are *not* recoverable from the Linguonnx card and had to be
#: read from the upstream source card. Each entry cites where it came from.
#:
#: ``aina-es-oc``: a full fine-tune of NLLB-200-600M for Spanish -> Aranese.
#: Aranese is not in NLLB, so Projecte Aina *added* a token for it - and chose
#: ``arn_Latn``, which collides with the ISO code for Mapudungun. The pair is
#: stated in the model's own codes; ``MODEL_CODE_ALIASES`` maps ``arn_Latn``
#: to ``oc`` so the routing graph never sees the collision.
#: Source: https://huggingface.co/projecte-aina/aina-translator-es-oc
#:   "Since the original NLLB-200-600M doesn't support Aranese, we added a new
#:    token ("arn_Latn") to enable translation into Aranese."
BILINGUAL_FINETUNES: Dict[str, Dict] = {
    "aina-es-oc": {
        "pair": ["spa_Latn", "arn_Latn"],
        "notes": "Spanish -> Aranese (Gascon Occitan). NLLB-200-600M fine-tune "
                 "by Projecte Aina; Aranese uses the added token 'arn_Latn'. "
                 "One-way: there is no Aranese -> Spanish direction.",
    },
    #: ProxectoNos' nos-coda_iacobus family: OpenNMT-py checkpoints exported as
    #: a Pegasus-shaped graph (see the arch docstring above `_arch`). Each is a
    #: single hand-verified pair, one-way - there is no reverse-direction repo
    #: for any of them.
    "nos-coda_iacobus-en-gl": {"pair": ["en", "gl"],
                               "notes": "OpenNMT-py English -> Galician."},
    "nos-coda_iacobus-es-gl": {"pair": ["es", "gl"],
                               "notes": "OpenNMT-py Spanish -> Galician."},
    "nos-coda_iacobus-pt-gl": {"pair": ["pt", "gl"],
                               "notes": "OpenNMT-py Portuguese -> Galician."},
    "nos-coda_iacobus-es-pt": {"pair": ["es", "pt"],
                               "notes": "OpenNMT-py Spanish -> Portuguese."},
    "nos-coda_iacobus-en-pt": {"pair": ["en", "pt"],
                               "notes": "OpenNMT-py English -> Portuguese."},
    "nos-coda_iacobus-en-es": {"pair": ["en", "es"],
                               "notes": "OpenNMT-py English -> Spanish."},

    #: Projecte AINA's `aina-translator-XX-YY` family. Verified by inspecting
    #: each repo's own `int8/tokenizer_config.json`: these are plain
    #: `MarianTokenizer` exports with a placeholder `source_lang`/`target_lang`
    #: ("src"/"tgt") and NO `additional_special_tokens` list at all - i.e. a
    #: genuinely bilingual tokenizer, not a multilingual one wearing a
    #: fine-tune. cardData.language (2 codes) agrees with the repo name for
    #: every entry below, so the pair is a cross-checked fact, not a guess.
    #: Source: https://huggingface.co/projecte-aina/aina-translator-<pair>
    "aina-translator-ca-de": {"pair": ["ca", "de"], "notes": "Marian, Catalan -> German."},
    "aina-translator-ca-en": {"pair": ["ca", "en"], "notes": "Marian, Catalan -> English."},
    "aina-translator-ca-es": {"pair": ["ca", "es"], "notes": "Marian, Catalan -> Spanish."},
    "aina-translator-ca-fr": {"pair": ["ca", "fr"], "notes": "Marian, Catalan -> French."},
    "aina-translator-ca-it": {"pair": ["ca", "it"], "notes": "Marian, Catalan -> Italian."},
    "aina-translator-ca-pt": {"pair": ["ca", "pt"], "notes": "Marian, Catalan -> Portuguese."},
    "aina-translator-ca-zh": {"pair": ["ca", "zh"], "notes": "Marian, Catalan -> Chinese."},
    "aina-translator-de-ca": {"pair": ["de", "ca"], "notes": "Marian, German -> Catalan."},
    "aina-translator-en-ca": {"pair": ["en", "ca"], "notes": "Marian, English -> Catalan."},
    "aina-translator-es-ca": {"pair": ["es", "ca"], "notes": "Marian, Spanish -> Catalan."},
    "aina-translator-eu-ca": {"pair": ["eu", "ca"], "notes": "Marian, Basque -> Catalan."},
    "aina-translator-fr-ca": {"pair": ["fr", "ca"], "notes": "Marian, French -> Catalan."},
    "aina-translator-gl-ca": {"pair": ["gl", "ca"], "notes": "Marian, Galician -> Catalan."},
    "aina-translator-it-ca": {"pair": ["it", "ca"], "notes": "Marian, Italian -> Catalan."},
    "aina-translator-pt-ca": {"pair": ["pt", "ca"], "notes": "Marian, Portuguese -> Catalan."},
    "aina-translator-zh-ca": {"pair": ["zh", "ca"], "notes": "Marian, Chinese -> Catalan."},

    #: `aina-translator-es-an` / `-es-ast`: unlike the pairs above, these ARE
    #: NLLB-200-600M fine-tunes and keep the full 256-code inventory in
    #: `additional_special_tokens` - so like `aina-es-oc`, the pair is stated
    #: in the model's own added-token codes, verified from each repo's
    #: `int8/added_tokens.json`. Asturian's `ast_Latn` is already a native
    #: NLLB-200 code (id 256016); Aragonese has none, so AINA added `arg_Latn`
    #: at id 256204, mirroring how they added `arn_Latn` for Aranese.
    #: cc-by-nc-4.0, unlike the Marian pairs above.
    #: Source: https://huggingface.co/projecte-aina/aina-translator-es-an ,
    #:         https://huggingface.co/projecte-aina/aina-translator-es-ast
    "aina-translator-es-an": {
        "pair": ["spa_Latn", "arg_Latn"],
        "notes": "Spanish -> Aragonese. NLLB-200-600M fine-tune by Projecte "
                 "Aina; Aragonese uses the added token 'arg_Latn'. One-way.",
    },
    "aina-translator-es-ast": {
        "pair": ["spa_Latn", "ast_Latn"],
        "notes": "Spanish -> Asturian. NLLB-200-600M fine-tune by Projecte "
                 "Aina; Asturian uses NLLB's native 'ast_Latn'. One-way.",
    },

    #: Masakhane's `m2m100_418M_<lang>_fr_rel_news_ft` / `_fr_<lang>_...`
    #: family: M2M100-418M fine-tunes for ten French <-> West African language
    #: pairs. Verified from each repo's `int8/generation_config.json`: the
    #: target is forced via `forced_bos_token_id` baked into the export
    #: (mirrors this library's own `target_token` mechanism, so no extra field
    #: is needed here), and cardData.language names exactly the two languages,
    #: agreeing with the repo name.
    #:
    #: The low-resource side (bam/bbj/ewe/fon/mos) does *not* get plain text -
    #: this comment previously claimed it did, and that claim was never
    #: checked against the export. Masakhane kept `facebook/m2m100_418M`'s
    #: original 100-language token set unmodified (verified against
    #: `int8/special_tokens_map.json` and `int8/added_tokens.json`, both
    #: byte-identical across all ten repos - none of them adds a token) and
    #: reused an *existing* M2M100 token, `__sw__` (Swahili), as the model's
    #: own stand-in for whichever of the five it does not have a token for.
    #: Every one of the ten repo cards says so explicitly, e.g.
    #: https://huggingface.co/Linguonnx/m2m100_418M_bam_fr_rel_news_ft-onnx :
    #: "You must set the source language on the tokenizer: `tokenizer.src_lang
    #: = "sw"` ... which is *not* the ISO code of Bambara." Without
    #: `native_codes` recording that reuse, `native_code("bam")` answers
    #: `"bam"`, `lang_id("bam")` raises `KeyError` for every call, and
    #: `forced_bos` does the same on whichever side is the *target* (M2M100's
    #: forced-token lookup here goes through this library's own
    #: `native_code`/`lang_id`, not the export's baked `forced_bos_token_id`).
    #: linguonnx#56 fixed the *shape* of this class of entry (no `languages`
    #: list -> read codes from the export); it did not check that the codes
    #: it read cover what the entry actually needs.
    #: Source: https://huggingface.co/masakhane/m2m100_418M_<pair> and each
    #: `Linguonnx/m2m100_418M_<pair>-onnx` Hub card's "Selecting the
    #: language" section.
    "m2m100_418M_bam_fr_rel_news_ft": {"pair": ["bam", "fr"], "native_codes": {"bm": "sw"}, "notes": "M2M100-418M fine-tune, Bambara -> French."},
    "m2m100_418M_bbj_fr_rel_news_ft": {"pair": ["bbj", "fr"], "native_codes": {"bbj": "sw"}, "notes": "M2M100-418M fine-tune, Ghomala -> French."},
    "m2m100_418M_fon_fr_rel_news_ft": {"pair": ["fon", "fr"], "native_codes": {"fon": "sw"}, "notes": "M2M100-418M fine-tune, Fon -> French."},
    "m2m100_418M_fr_bam_rel_news_ft": {"pair": ["fr", "bam"], "native_codes": {"bm": "sw"}, "notes": "M2M100-418M fine-tune, French -> Bambara."},
    "m2m100_418M_fr_bbj_rel_news_ft": {"pair": ["fr", "bbj"], "native_codes": {"bbj": "sw"}, "notes": "M2M100-418M fine-tune, French -> Ghomala."},
    "m2m100_418M_fr_ewe_rel_news_ft": {"pair": ["fr", "ewe"], "native_codes": {"ee": "sw"}, "notes": "M2M100-418M fine-tune, French -> Ewe."},
    "m2m100_418M_fr_fon_rel_news_ft": {"pair": ["fr", "fon"], "native_codes": {"fon": "sw"}, "notes": "M2M100-418M fine-tune, French -> Fon."},
    "m2m100_418M_fr_mos_rel_news_ft": {"pair": ["fr", "mos"], "native_codes": {"mos": "sw"}, "notes": "M2M100-418M fine-tune, French -> Mossi."},
    "m2m100_418M_mos_fr_rel_news_ft": {"pair": ["mos", "fr"], "native_codes": {"mos": "sw"}, "notes": "M2M100-418M fine-tune, Mossi -> French."},
    #: Published after the above: same family, same shape. cardData.language
    #: names exactly en/ha (Hausa has its own M2M100 639-1 token, unlike the
    #: bam/bbj/ewe/fon/mos low-resource sides above), and its own
    #: generation_config.json bakes in forced_bos_token_id=128034.
    #: Source: https://huggingface.co/masakhane/m2m100_418M_en_hau_rel_news_ft
    "m2m100_418M_en_hau_rel_news_ft": {"pair": ["en", "ha"], "notes": "M2M100-418M fine-tune, English -> Hausa."},
    #: The rest of the family that has its own M2M100 token on the African
    #: side. Each export bakes the target into `forced_bos_token_id`: `__ig__`
    #: for en->ibo, `__en__` for the three into English, and `__sw__` (128088)
    #: for en->lug, which upstream chose although M2M100 has `__lg__`. The
    #: source token of the into-English models is not in any file: on 50
    #: FLORES-200 devtest sentences the African side's own token scores chrF
    #: 41.01 (ig) vs 39.99 (sw), 38.79 (ha) vs 38.08 (sw) and 33.32 (lg) vs
    #: 33.45 (sw), so each takes its own token. Ewe has no M2M100 token; the
    #: card selects `sw` for it, which scores 31.53 against 30.90 for `en`.
    #: Source: https://huggingface.co/masakhane/m2m100_418M_<pair>
    "m2m100_418M_en_ibo_rel_news_ft": {"pair": ["en", "ig"], "notes": "M2M100-418M fine-tune, English -> Igbo."},
    "m2m100_418M_ibo_en_rel_news_ft": {"pair": ["ig", "en"], "notes": "M2M100-418M fine-tune, Igbo -> English."},
    "m2m100_418M_hau_en_rel_news_ft": {"pair": ["ha", "en"], "notes": "M2M100-418M fine-tune, Hausa -> English."},
    "m2m100_418M_en_lug_rel_news_ft": {"pair": ["en", "lg"], "native_codes": {"lg": "sw"}, "notes": "M2M100-418M fine-tune, English -> Luganda. Its Luganda target token is '__sw__'."},
    "m2m100_418M_lug_en_rel_news_ft": {"pair": ["lg", "en"], "notes": "M2M100-418M fine-tune, Luganda -> English."},
    "m2m100_418M_ewe_fr_rel_news_ft": {"pair": ["ewe", "fr"], "native_codes": {"ee": "sw"}, "notes": "M2M100-418M fine-tune, Ewe -> French."},

    #: DSFSI (Data Science for Social Impact, University of Pretoria)
    #: fine-tunes of `facebook/m2m100_418M`, same shape as the Masakhane
    #: entries above: the card declares 2 languages but the tokenizer still
    #: carries the base model's full 100-language `added_tokens.json`/
    #: `special_tokens_map.json` inventory. Northern Sotho / Sepedi's own
    #: token is `__ns__` (m2m100 spells it with the ISO 639-1 code `ns`, not
    #: the BCP-47/ISO 639-3 macrolanguage code `nso`); `to_bcp47("ns")`
    #: cannot resolve it (it is not a registered IANA subtag on its own), so
    #: routing uses `nso` and `native_codes` carries the model's own `ns`
    #: spelling through to the tokenizer - same fix shape as PR #56, not a
    #: `normalize_tag` alias.
    #: Source: https://huggingface.co/dsfsi/m2m100_418m-eng-nso ,
    #: https://huggingface.co/dsfsi/m2m100_418m-nso-eng
    "m2m100_418m-eng-nso": {"pair": ["en", "nso"], "native_codes": {"nso": "ns"},
                            "notes": "DSFSI M2M100-418M fine-tune, English -> "
                                     "Northern Sotho/Sepedi (nso). Card declares "
                                     "2 languages; tokenizer carries the base "
                                     "model's full 100-language inventory, 98 "
                                     "unclaimed. nso's own token is '__ns__'."},
    "m2m100_418m-nso-eng": {"pair": ["nso", "en"], "native_codes": {"nso": "ns"},
                            "notes": "DSFSI M2M100-418M fine-tune, Northern "
                                     "Sotho/Sepedi (nso) -> English. Card "
                                     "declares 2 languages; tokenizer carries "
                                     "the base model's full 100-language "
                                     "inventory, 98 unclaimed. nso's own token "
                                     "is '__ns__'."},

    #: DSFSI fine-tunes of `facebook/nllb-200-distilled-600M`, one direction
    #: each. The tokenizer keeps the base model's 202 language tokens; the card
    #: names the two languages and selects them with NLLB's own tokens
    #: (`src_lang="eng_Latn"` and the target's FLORES code).
    #: Source: https://huggingface.co/dsfsi/nllb_200_distilled_600m-<pair>
    "nllb_200_distilled_600m-eng-amh": {"pair": ["en", "am"], "native_codes": {"en": "eng_Latn", "am": "amh_Ethi"}, "notes": "DSFSI NLLB-200-600M fine-tune, English -> Amharic."},
    "nllb_200_distilled_600m-amh-eng": {"pair": ["am", "en"], "native_codes": {"en": "eng_Latn", "am": "amh_Ethi"}, "notes": "DSFSI NLLB-200-600M fine-tune, Amharic -> English."},
    "nllb_200_distilled_600m-eng-yor": {"pair": ["en", "yo"], "native_codes": {"en": "eng_Latn", "yo": "yor_Latn"}, "notes": "DSFSI NLLB-200-600M fine-tune, English -> Yoruba."},
    "nllb_200_distilled_600m-yor-eng": {"pair": ["yo", "en"], "native_codes": {"en": "eng_Latn", "yo": "yor_Latn"}, "notes": "DSFSI NLLB-200-600M fine-tune, Yoruba -> English."},
    "nllb_200_distilled_600m-eng-zul": {"pair": ["en", "zu"], "native_codes": {"en": "eng_Latn", "zu": "zul_Latn"}, "notes": "DSFSI NLLB-200-600M fine-tune, English -> Zulu."},
    "nllb_200_distilled_600m-zul-eng": {"pair": ["zu", "en"], "native_codes": {"en": "eng_Latn", "zu": "zul_Latn"}, "notes": "DSFSI NLLB-200-600M fine-tune, Zulu -> English."},

    #: ProxectoNos' `nos-mt-*` family - the same OpenNMT-py/Pegasus-shaped
    #: export as `nos-coda_iacobus`, one hand-verified one-way pair each,
    #: cardData.language agreeing with the repo name.
    #: Source: https://huggingface.co/proxectonos/Nos_MT-CT2-<pair> (and
    #: proxectonos/es-arg, proxectonos/es-arn, proxectonos/es-ast).
    "nos-mt-en-gl": {"pair": ["en", "gl"], "notes": "OpenNMT-py English -> Galician."},
    "nos-mt-es-gl": {"pair": ["es", "gl"], "notes": "OpenNMT-py Spanish -> Galician."},
    "nos-mt-gl-en": {"pair": ["gl", "en"], "notes": "OpenNMT-py Galician -> English."},
    "nos-mt-gl-es": {"pair": ["gl", "es"], "notes": "OpenNMT-py Galician -> Spanish."},
    "nos-mt-es-ast": {"pair": ["es", "ast"], "notes": "OpenNMT-py Spanish -> Asturian."},
    "nos-mt-es-arg": {"pair": ["es", "an"], "notes": "OpenNMT-py Spanish -> Aragonese (card: 'an')."},
    "nos-mt-es-arn": {"pair": ["es", "oc"], "notes": "OpenNMT-py Spanish -> Aranese, card records it as 'oc'."},

    #: Softcatalà's Marian exports into Catalan, same tokenizer shape as the
    #: `aina-translator-ca-*` pairs above (verified the same way: card
    #: language agrees with the repo name, no multilingual token inventory).
    #: Source: https://huggingface.co/softcatala/translate-eus-cat ,
    #:         https://huggingface.co/softcatala/translate-oci-cat
    "translate-eus-cat": {"pair": ["eu", "ca"], "notes": "Marian, Basque -> Catalan."},
    "translate-oci-cat": {"pair": ["oc", "ca"], "notes": "Marian, Occitan -> Catalan."},

    #: VinAI Translate: an mBART fine-tune that keeps mBART-cc25's 25-code
    #: token inventory but translates one way only. The card declares
    #: `vi`/`en`; the direction is VinAI's own, with the reverse published as
    #: a separate model (`vinai/vinai-translate-en2vi-v2`). The model's own
    #: tokens (`vi_VN`, `en_XX`) are read from the export by
    #: `_mbart_native_codes`.
    #: Source: https://github.com/VinAIResearch/VinAI_Translate
    #:   "Vietnamese-to-English translation ... src_lang="vi_VN" ...
    #:    decoder_start_token_id=tokenizer_vi2en.lang_code_to_id["en_XX"]"
    "vinai-translate-vi2en-v2": {
        "pair": ["vi", "en"],
        "notes": "VinAI Translate (mBART), Vietnamese -> English. One-way: "
                 "VinAI publishes English -> Vietnamese as a separate model.",
    },
}

#: RESOLVED. A Marian *group* export's real coverage is always read from its
#: own `vocab.json` (`_marian_group_entry`), never guessed from the repo
#: name - whether the name hides a recognised ISO 639-5 collection code
#: (`opus-mt-itc-itc`, `opus-mt-gmq-en`, `opus-mt-tc-big-zle-en`: these raise
#: `GroupModel` out of `_marian_pair`) or an underscore-joined macro-language
#: name that isn't a registered collection at all (`cat_oci_spa` -
#: `tag_scope("cat_oci_spa")` is `None`, so `opus-mt-tc-big-cat_oci_spa-en`/
#: `opus-mt-tc-big-en-cat_oci_spa` never reach that path and are matched by
#: name in `translate_entries` instead, but resolved through the exact same
#: `_marian_group_entry`).
#:
#: A `>>xxx<<` target-prefix token set makes an export many-to-many (the
#: token is mandatory). **No** tokens at all is not a defect - some group
#: exports genuinely have nothing to disambiguate:
#:
#: - `opus-mt-tc-big-cat_oci_spa-en`, `opus-mt-gmq-en`,
#:   `opus-mt-tc-big-zle-en`: many sources, one fixed target (`en` every
#:   time so far), each confirmed by the repo name's final segment matching
#:   one of the card's own declared languages, with the rest of the card
#:   becoming the source set. Represented as `src_languages`/`tgt_languages`,
#:   the directional-coverage shape IndicTrans2 already uses.
#: - `opus-mt-tc-big-en-cat_oci_spa`: the reverse direction, which *does*
#:   carry `>>cat<<`/`>>oci<<`/`>>spa<<` tokens matching the card's three
#:   non-English languages exactly, so it takes the many-to-many branch
#:   instead.
#:
#: All of the above verified with real translations (see the PR
#: description); none of them are guessed at, from either the family code or
#: the token count alone.
_KNOWN_UNRESOLVED_GROUP_MODELS: Tuple[str, ...] = ()

#: RESOLVED. Both of the architecture-classification gaps found while closing
#: the "43 missing models" registry-completeness bug are now handled directly
#: by `_arch()`, from the artifacts rather than `config.model_type` alone:
#:
#: - `aina-translator-ca-<xx>` / `<xx>-ca` (14 of the 18 Catalan pairs; the
#:   other 4 - `ca-zh`, `zh-ca`, `es-an`, `es-ast` - already resolved fine):
#:   the graph reports `model_type: m2m_100`, but the repo ships a *dual*
#:   `source.spm` + `target.spm` + `vocab.json` - the Marian tokenizer shape,
#:   which M2M100 never has (a single merged `sentencepiece.bpe.model`
#:   instead). `_arch()` now checks for that dual-SPM pair before consulting
#:   `model_type` at all, so it reads `marian` regardless of the graph's own
#:   tag. Confirmed end to end, not just on the tokenizer: both directions of
#:   `aina-translator-ca-en` and `aina-translator-de-ca` were loaded and run
#:   for real (see the PR description for the translated output).
#:   `special_tokens_map.json` is also read now (`_marian_special_tokens` in
#:   `tokenizers.py`), because this family spells its pad token `<blank>`
#:   where opus-mt spells it `<pad>` - `MarianTokenizer`'s old hardcoded
#:   default would `KeyError` on this family's vocabulary.
#: - `translate-eus-cat`, `translate-oci-cat` (Softcatalà): `model_type:
#:   pegasus`, same as ProxectoNos' `nos-mt-*`/`nos-coda_iacobus-*`, but a
#:   third tokenizer shape hides under that one tag - a `tokenizers`-library
#:   `tokenizer.json` (Unigram model, HF-fast-tokenizer-shaped) rather than
#:   either OpenNMT-BPE vocab shape. `_arch()` now returns `pegasus-fast` for
#:   it, and `FastUnigramTokenizer` (`tokenizers.py`) loads it with the
#:   `tokenizers` package instead of `sentencepiece`. Both directions were
#:   run for real; see the PR description.
#:
_KNOWN_ARCH_MISMATCH: Tuple[str, ...] = ()

#: Exports this library cannot tokenize the way the model was trained, keyed
#: by model id. ``translate_entries`` skips them with the reason.
_UNSUPPORTED_TOKENIZATION: Dict[str, str] = {}

#: Hand-verified fix-ups for a *multilingual* Marian export whose target is
#: chosen by a `<2xx>` prefix token read straight out of its own vocab.json
#: (see :func:`_marian_multilingual_languages`). Keyed by model id.
#:
#: ``liv4ever-mt``: TartuNLP's vocabulary spells Livonian's token `<2li>`.
#: ISO assigns `li` to Limburgish, so publishing the raw code as-is would make
#: the graph believe this model translates Limburgish. `native_codes` records
#: the true mapping so `TranslationModel` still sends the model its own
#: `<2li>` token, while the graph only ever sees the correct BCP-47 `liv`.
#: Source: https://huggingface.co/tartuNLP/liv4ever-mt (model card language table).
MARIAN_MULTILINGUAL_OVERRIDES: Dict[str, Dict] = {
    "liv4ever-mt": {
        "code_fixups": {"li": "liv"},
        "notes": "en/et/lv <-> Livonian (liv). Target chosen by a <2xx> "
                 "prefix token; the vocabulary spells Livonian '<2li>', which "
                 "collides with ISO's 'li' (Limburgish) - fixed up to 'liv'.",
    },
}

#: Hand-verified covering sets for a *multilingual* model whose tokenizer
#: over-claims: a fine-tune keeps its base's whole token inventory, so
#: `_multilingual_languages` would read 100 languages off a model finetuned
#: for eight. `_assert_declared_covers` refuses those; an entry here is how a
#: maintainer states the real set instead. `native_codes` records the model's
#: own spelling wherever BCP-47 normalisation loses it.
#:
#: ``m2m100-418M-smugri``: TartuNLP's Finno-Ugric fine-tune of M2M100-418M.
#: The card names en/et/fi/lv/liv/vro/sma/sme, and each of the four added
#: languages has a real token in the export's own `added_tokens.json`
#: (``__liv__``, ``__vro__``, ``__sma__``, ``__sme__``) - so the set is both
#: card-declared and token-backed. The other 96 M2M100 tokens survive in the
#: tokenizer but the weights were finetuned away from them; publishing them
#: advertised ``th -> sw`` through a Livonian model.
#: Source: https://huggingface.co/tartuNLP/m2m100_418M_smugri
#:
#: ``IbRo-nllb``: Transducens' NLLB-1.3B fine-tune for the languages of the
#: Iberian Peninsula (WMT24 shared task). The card lists seven trained
#: directions, each both ways: Spanish with Asturian, Aragonese, Aranese,
#: Galician, Catalan and Valencian, and Catalan with Aranese. The fine-tune
#: adds three tokens after ``<mask>``: ``arg_Latn``, ``arn_Latn`` (Aranese,
#: not Mapudungun ``arn``) and ``val_Latn`` (Valencian). ``tokenizer.json``
#: states their ids. Aranese is ``oc``, as for ``aina-es-oc`` and
#: ``nos-mt-es-arn`` (see ``MODEL_CODE_ALIASES``). Valencian is
#: left out: the router treats ``ca-valencia`` as ``ca``, and a separate
#: Valencian node served only by this 3 GB model would take ``ca-valencia``
#: requests away from the small Catalan models and fail them under a 500 MB
#: budget.
#: Source: https://huggingface.co/Transducens/IbRo-nllb
#:
#: ``arat5-arabic-dialects-translation``: PRAli22's AraT5 fine-tune that
#: rewrites dialectal Arabic as Modern Standard Arabic, which is ``ar`` here
#: (``arb`` normalises to it). It is ``t5-fast``: a T5 with a
#: ``tokenizer.json`` and no prefix, so nothing in the export names a
#: language. The card names no varieties and its dataset
#: (``PRAli22/Arabic_dialects_to_MSA``, 145541 source/target rows) labels
#: none, so the sources come from the data itself. 1979 MSA targets recur
#: exactly 30 times, in 30 aligned blocks: MADAR's 25 city dialects plus a
#: repeat of its five-city corpus (Beirut, Cairo, Doha, Rabat, Tunis). The
#: rest of the rows are those five cities' larger MADAR corpus and a
#: Syrian, Palestinian, Tunisian, Moroccan and Algerian corpus. A variety is
#: listed when its city block is named by its own dialect features and has
#: test sentences: FLORES-200 for acm, aeb, apc (with ajp_Arab, merged into
#: apc), ars, ary and arz, the training rows of that block otherwise.
#: Hijazi (acw), Omani (acx) and Saidi (aec) are in the data too, but which
#: block holds them is not settled, so they are not listed. Every source was
#: checked against the PyTorch checkpoint, greedy, token for token.
#: Sources: https://huggingface.co/PRAli22/arat5-arabic-dialects-translation,
#: https://huggingface.co/datasets/PRAli22/Arabic_dialects_to_MSA
#:
#: ``afrigloss-nllb-600m`` and ``afrigloss-nllb-1.3b``: AfriSpeech's
#: glossary-constrained LoRA fine-tunes of NLLB-200. The card states English
#: and French into seven languages. Its training sets,
#: ``AfriSpeech/gloss-mt-train-en`` and ``-fr``, have English and French
#: sources; they hold subsets for hundreds of targets, but the card claims
#: these seven. The targets use the base NLLB-200 tokens; Twi is
#: ``twi_Latn``, as the card names it. Their ``tokenizer.json`` adds a
#: word-break text token - see ``SpmSeq2SeqTokenizer``.
#: Source: https://huggingface.co/AfriSpeech/afrigloss-nllb-1.3b
AFRIGLOSS_NLLB_SOURCES = ["en", "fr"]
AFRIGLOSS_NLLB_TARGETS = ["ee", "ha", "ig", "sn", "sw", "tw", "yo"]

MULTILINGUAL_LANGUAGE_OVERRIDES: Dict[str, Dict] = {
    "arat5-arabic-dialects-translation": {
        "src_languages": ["acm", "aeb", "afb", "apc", "apd", "arq",
                          "ars", "ary", "arz", "ayl", "ayn", "ayp"],
        "tgt_languages": ["ar"],
        "notes": "PRAli22 AraT5 fine-tune that rewrites dialectal Arabic as "
                 "Modern Standard Arabic. Trained on MADAR's city dialects "
                 "and a Levantine and Maghrebi corpus, short travel and "
                 "conversation sentences. The input carries no dialect "
                 "label. Gulf, Iraqi, Mosul, Levantine, Egyptian, Sudanese, "
                 "Algerian, Libyan, Moroccan, Tunisian, Najdi and Sanaani "
                 "sources are registered.",
    },
    "IbRo-nllb": {
        "languages": ["an", "ast", "ca", "es", "gl", "oc"],
        "native_codes": {"an": "arg_Latn", "ast": "ast_Latn", "ca": "cat_Latn",
                         "es": "spa_Latn", "gl": "glg_Latn", "oc": "arn_Latn"},
        "directions": sorted(
            [edge for other in ("an", "ast", "ca", "gl", "oc")
             for edge in (["es", other], [other, "es"])]
            + [["ca", "oc"], ["oc", "ca"]]),
        "notes": "Transducens NLLB-1.3B fine-tune for the languages of Spain. "
                 "Trained directions: Spanish <-> Asturian, Aragonese, "
                 "Aranese, Galician, Catalan, and Catalan <-> Aranese. "
                 "Coverage is these 12 edges, not the 202 tokens the base "
                 "tokenizer still carries. The Valencian token val_Latn is "
                 "not registered; ca-valencia routes as ca.",
    },
    **{model_id: {
        "languages": sorted(AFRIGLOSS_NLLB_SOURCES + AFRIGLOSS_NLLB_TARGETS),
        "native_codes": {"ee": "ewe_Latn", "en": "eng_Latn", "fr": "fra_Latn",
                         "ha": "hau_Latn", "ig": "ibo_Latn", "sn": "sna_Latn",
                         "sw": "swh_Latn", "tw": "twi_Latn", "yo": "yor_Latn"},
        "directions": [[src, tgt] for src in AFRIGLOSS_NLLB_SOURCES
                       for tgt in AFRIGLOSS_NLLB_TARGETS],
        "notes": "AfriSpeech glossary-constrained NLLB-200 fine-tune. Trained "
                 "directions: English and French into Twi, Swahili, Yoruba, "
                 "Hausa, Igbo, Ewe and Shona. Coverage is these 14 edges, "
                 "not the 202 tokens the base tokenizer still carries. A "
                 "target-language term in angle brackets in the source, "
                 "<term>, is carried into the output with its brackets.",
    } for model_id in ("afrigloss-nllb-600m", "afrigloss-nllb-1.3b")},
    "m2m100-418M-smugri": {
        "languages": ["en", "et", "fi", "lv", "liv", "vro", "sma", "se"],
        "native_codes": {"se": "sme"},
        "notes": "TartuNLP Finno-Ugric fine-tune of M2M100-418M. Coverage is "
                 "the card's eight languages, not the 104 tokens the base "
                 "tokenizer still carries.",
    },
}

#: Ugiat's MADLAD-400-3B fine-tunes. Each keeps every `<2xx>` piece of the
#: base vocabulary, so reading coverage off the vocabulary would register it
#: for all of MADLAD's languages, where the newer upload date makes it win
#: every tie against `madlad400-3b-mt`. Coverage is what each card says the
#: model was trained for. `native_codes` names the new piece, which
#: `translate_entries` checks against the repository's own `spiece.model`.
#:
#: Aranese is `oc`, as for IbRo-nllb, and its piece is `<2oc_aranes>`. The
#: regional Spanish models translate into `es-ES` and `es-419` from every
#: language of the base vocabulary, as their cards state; those two tags
#: become graph nodes, and a request the size cap keeps away from them routes
#: as `es`.
#: Sources: https://huggingface.co/Ugiat/madlad400-3b-mt-oc_aranes,
#: https://huggingface.co/Ugiat/madlad400-3b-mt-ast-an-oc_aranes,
#: https://huggingface.co/Ugiat/madlad400-3b-mt-es_ES,
#: https://huggingface.co/Ugiat/madlad400-3b-mt-es_419
_ARANESE_SOURCES = ("ca", "en", "es", "fr")
MADLAD_FINETUNES: Dict[str, Dict] = {
    "madlad400-3b-mt-oc_aranes": {
        "languages": sorted(_ARANESE_SOURCES + ("oc",)),
        "native_codes": {"oc": "oc_aranes"},
        "directions": sorted(edge for other in _ARANESE_SOURCES
                             for edge in (["oc", other], [other, "oc"])),
        "notes": "Ugiat MADLAD-400-3B fine-tune for Aranese, the Occitan of "
                 "the Val d'Aran. Trained directions: Catalan, Spanish, "
                 "English and French <-> Aranese. The <2oc_aranes> piece "
                 "selects Aranese.",
    },
    "madlad400-3b-mt-ast-an-oc_aranes": {
        "languages": sorted(_ARANESE_SOURCES + ("an", "ast", "oc")),
        "native_codes": {"oc": "oc_aranes"},
        "directions": sorted(edge for other in _ARANESE_SOURCES
                             for lang in ("an", "ast", "oc")
                             for edge in ([lang, other], [other, lang])),
        "notes": "Ugiat MADLAD-400-3B fine-tune for Asturian, Aragonese and "
                 "Aranese. Trained directions: Catalan, Spanish, English and "
                 "French <-> each of the three. The <2ast> and <2oc_aranes> "
                 "pieces are new; <2an> is the base piece, retrained.",
    },
    "madlad400-3b-mt-es_ES": {
        "tgt_languages": ["es-ES"],
        "native_codes": {"es-ES": "es_ES"},
        "notes": "Ugiat MADLAD-400-3B fine-tune that writes Spanish as used "
                 "in Spain (vosotros, movil, ordenador). It translates into "
                 "es-ES only, from every language of the base vocabulary.",
    },
    "madlad400-3b-mt-es_419": {
        "tgt_languages": ["es-419"],
        "native_codes": {"es-419": "es_419"},
        "notes": "Ugiat MADLAD-400-3B fine-tune that writes neutral Latin "
                 "American Spanish (ustedes, computadora, celular). It "
                 "translates into es-419 only, from every language of the "
                 "base vocabulary.",
    },
}

#: Decoder-only translators, prompted with a source and a target language
#: tag. The prompt is prose on the model card, so it is quoted here, keyed by
#: model id, like `T5_PREFIX_MODELS`. `language_token` is the tag's spelling
#: in the prompt; `translate_entries` checks that each one is a single added
#: token of the export's own `tokenizer.json`, because a tag that splits into
#: pieces does not fail - the model reads it as text.
#:
#: Projecte AINA's Plume models are Gemma-2B models trained only on
#: Catalan-centric parallel data. The card states 16 supervised directions,
#: Catalan <-> each of the other eight languages, and 56 zero-shot ones.
#: Only the supervised directions are registered; the router reaches the
#: others through Catalan.
#: Source: https://huggingface.co/projecte-aina/Plume32k ,
#:         https://huggingface.co/projecte-aina/Plume128k
#:   prompt = '<s> [{}] {} \n[{}]'.format(src_lang_code, sentence, tgt_lang_code)
_PLUME_CODES = {"ca": "cat_Latn", "de": "deu_Latn", "en": "eng_Latn",
                "es": "spa_Latn", "eu": "eus_Latn", "fr": "fra_Latn",
                "gl": "glg_Latn", "it": "ita_Latn", "pt": "por_Latn"}
_PLUME = {
    "prompt_template": "<s> [{src}] {text} \n[{tgt}]",
    "language_token": "[{code}]",
    "languages": sorted(_PLUME_CODES),
    "native_codes": dict(_PLUME_CODES),
    "directions": sorted(edge for other in _PLUME_CODES if other != "ca"
                         for edge in (["ca", other], [other, "ca"])),
}
CAUSAL_LM_MODELS: Dict[str, Dict] = {
    "Plume32k": dict(_PLUME, notes=(
        "Projecte AINA Plume, 2B Gemma-architecture decoder-only translator "
        "with a 32k vocabulary, trained only on Catalan-centric parallel data. "
        "Registered directions: Catalan <-> German, English, Spanish, Basque, "
        "French, Galician, Italian and Portuguese, the 16 supervised ones.")),
    "Plume128k": dict(_PLUME, notes=(
        "Projecte AINA Plume, 2B Gemma-architecture decoder-only translator "
        "with a 128k vocabulary, trained only on Catalan-centric parallel "
        "data. Registered directions: Catalan <-> German, English, Spanish, "
        "Basque, French, Galician, Italian and Portuguese, the 16 supervised "
        "ones.")),
}

#: Canonical spelling for the licence ids the Hub reports lowercased.
LICENSE_DISPLAY: Dict[str, str] = {
    "apache-2.0": "Apache-2.0",
    "mit": "MIT",
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "gpl-3.0": "GPL-3.0",
    "agpl-3.0": "AGPL-3.0",
    "afl-3.0": "AFL-3.0",
}

#: Exports whose upstream terms do not allow redistribution, keyed by model
#: id. ``_license_of`` refuses them with the reason, whatever their card says.
#:
#: ``arabic-MARBERT-dialect-identification-city``: the fine-tune
#: (`Ammar-alhaj-ali/arabic-MARBERT-dialect-identification-city`) declares no
#: licence on its card and ships no LICENSE file, so no redistribution is
#: granted. Its base model is restricted too: the MARBERT repository says the
#: checkpoints "are available on Huggingface website for direct download and
#: use exclusively for research. For commercial use, please contact the
#: authors". Source: https://github.com/UBC-NLP/marbert, section 6.
UNREDISTRIBUTABLE: Dict[str, str] = {
    "arabic-MARBERT-dialect-identification-city": (
        "MARBERT city classifier: the upstream fine-tune declares no licence "
        "and ships no LICENSE file, and its MARBERT base is released "
        "'exclusively for research' (github.com/UBC-NLP/marbert, section 6). "
        "No term grants redistribution, so linguonnx does not register it"),
}

#: Models that stay on the Hub and leave the registry, because they do not
#: translate and another model serves the pair. A low score alone never earns
#: a place here: that model stays and loses in ranking. The repo outlives its
#: entry so that installed versions which still route to it keep working.
WITHDRAWN: Dict[str, str] = {
    "opus-mt-en-jap": (
        "does not translate: chrF 6.1 on FLORES-200 devtest, and it answers "
        "any input in the register of its scripture training corpus. "
        "M2M100, NLLB and MADLAD serve en -> ja"),
}

#: Licence -> routing tier. The graph will not put a more restrictive tier into
#: a caller's output than they asked for, so this classification is load-bearing.
LICENSE_TIERS: Dict[str, str] = {
    "Apache-2.0": "permissive",
    "MIT": "permissive",
    "CC-BY-4.0": "permissive",
    "CC-BY-SA-3.0": "share-alike",
    "CC-BY-SA-4.0": "share-alike",
    "GPL-3.0": "share-alike",
    "AGPL-3.0": "share-alike",
    "AFL-3.0": "permissive",
    "CC-BY-NC-4.0": "non-commercial",
}

#: Base model of a fine-tune whose card licence does not carry the base
#: model's terms. The export cards name only the upstream repo, so the base
#: is recorded here by hand; the registry test that every ``arch: nllb``
#: entry is non-commercial catches a fine-tune missing from this table.
#: Source: https://huggingface.co/dsfsi/nllb_200_distilled_600m-eng-amh ,
#: https://huggingface.co/Transducens/IbRo-nllb
FINE_TUNE_BASES: Dict[str, str] = {
    "nllb_200_distilled_600m-eng-amh": "facebook/nllb-200-distilled-600M",
    "nllb_200_distilled_600m-amh-eng": "facebook/nllb-200-distilled-600M",
    "nllb_200_distilled_600m-eng-yor": "facebook/nllb-200-distilled-600M",
    "nllb_200_distilled_600m-yor-eng": "facebook/nllb-200-distilled-600M",
    "nllb_200_distilled_600m-eng-zul": "facebook/nllb-200-distilled-600M",
    "nllb_200_distilled_600m-zul-eng": "facebook/nllb-200-distilled-600M",
    "IbRo-nllb": "facebook/nllb-200-1.3B",
}

#: Base models whose licence binds every fine-tune, whatever licence the
#: fine-tune's card states. Each fine-tune gets ``license_tier:
#: non-commercial`` and this text as ``license_note``.
NON_COMMERCIAL_BASES: Dict[str, str] = {
    "facebook/nllb-200-distilled-600M": "fine-tune of NLLB-200 (CC-BY-NC-4.0)",
    "facebook/nllb-200-1.3B": "fine-tune of NLLB-200 (CC-BY-NC-4.0)",
    "facebook/nllb-200-distilled-1.3B": "fine-tune of NLLB-200 (CC-BY-NC-4.0)",
    "facebook/nllb-200-3.3B": "fine-tune of NLLB-200 (CC-BY-NC-4.0)",
}


# ---------------------------------------------------------------------------
# Specialist provenance
# ---------------------------------------------------------------------------
#
# `linguonnx.translate.graph.SPECIALIST_MAP` breaks routing ties in favour of
# the institution that owns a language over a generalist that merely covers
# it. Two registry fields feed that: `provenance_org` (who trained/fine-tuned
# it) and `release_date` (when the *upstream* model was first published).
#
# Both are derived here from the model_id, by prefix - the same naming
# convention the registry already relies on elsewhere (`MODEL_ID_OVERRIDES`,
# `BILINGUAL_FINETUNES`) - never guessed from `cardData`, which does not
# reliably name the training institution for most of these repos.
#
# `release_date` is the upstream repo's own `createdAt` on the Hub, read by
# hand from each institution's *source* repo - never `Linguonnx`'s own
# mirror, whose `createdAt`/`lastModified` are always close to "now" (that is
# when the export happened, not when the weights were trained) and would
# silently promote whatever this project re-uploaded most recently. Not every
# institution's date could be verified in one pass; a prefix with no date
# below stays undated on purpose (`_recency_sort_value` treats that as
# "unknown", which never wins a recency comparison) rather than guess.
#
# Ordered longest-prefix-first-in-effect by construction: `_provenance_for`
# walks this in order and returns the first prefix match, and no prefix here
# is itself a prefix of another, so match order does not matter today - kept
# as a tuple (not a dict) so a future ambiguous prefix pair has to be ordered
# on purpose instead of silently depending on dict insertion order.
PROVENANCE_BY_PREFIX: Tuple[Tuple[str, str, Optional[str]], ...] = (
    # HiTZ (Basque). Sampled from `HiTZ/mt-hitz-es-eu` on the Hub.
    ("mt-hitz-", "HiTZ", "2024-06-17"),
    # Proxecto Nós (Galician, and Asturian by proximity - see
    # linguonnx.translate.graph.SPECIALIST_MAP). Covers both the `nos-mt-*`
    # and `nos-coda_iacobus-*` OpenNMT-py families. No upstream date verified
    # yet for the `proxectonos` org repos; left undated rather than guessed.
    ("nos-", "Proxecto Nós", None),
    # Projecte AINA (Catalan, and Aragonese/Occitan-Aranese by proximity).
    # Sampled from `projecte-aina/aina-translator-es-ca`.
    ("aina-", "Projecte AINA", "2024-02-09"),
    # AI4Bharat / IndicTrans2. Sampled from
    # `ai4bharat/indictrans2-en-indic-dist-200M`.
    ("indictrans2", "AI4Bharat", "2023-09-12"),
    # TartuNLP's smugri (Finno-Ugric minority languages) M2M100 fine-tune.
    # Date not verified against the actual upstream `tartuNLP` repo yet.
    ("m2m100-418m-smugri", "TartuNLP", None),
    # liv4ever (Livonian). Sampled from `tartuNLP/liv4ever-mt` - the project
    # is TartuNLP-hosted but is its own named specialist for `liv`
    # specifically, distinct from the general smugri model above.
    ("liv4ever", "liv4ever", "2022-03-10"),
    # Masakhane's `_rel_news_ft` M2M100 fine-tunes (West-African pairs).
    # Sampled from `masakhane/m2m100_418M_fr_bam_rel_news_ft`; all of the
    # family share one release wave, so one verified date stands for it.
    ("m2m100_418m_", "Masakhane", "2022-04-09"),
)


def _provenance_for(model_id: str) -> Tuple[Optional[str], Optional[str]]:
    """``(org, release_date)`` for a model_id, or ``(None, None)``.

    Most registry entries have no specialist claim at all - a plain OPUS-MT,
    NLLB, or M2M100-base export - and get ``(None, None)``, which is exactly
    :class:`linguonnx.translate.graph.Capability`'s own default: no provenance
    field is written into the JSON for those, so old registries and new ones
    read the same absence the same way.
    """
    lowered = model_id.lower()
    for prefix, org, release_date in PROVENANCE_BY_PREFIX:
        if lowered.startswith(prefix):
            return org, release_date
    return None, None

#: Side files per architecture: registry key -> filename in the repo.
#: A file that is absent from the repo is dropped from the entry, except for
#: the ones listed in REQUIRED_SIDE_FILES.
SIDE_FILES: Dict[str, Dict[str, str]] = {
    "marian": {
        "source_spm": "source.spm",
        "target_spm": "target.spm",
        "vocab": "vocab.json",
        # Optional: a model trained with separate vocabularies numbers its
        # target pieces in this file, and `vocab.json` holds the source ids.
        "target_vocab": "target_vocab.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
        # Optional: not every Marian export ships one, but when it does it is
        # the ground truth for the pad/eos/unk *strings* - see
        # `_marian_special_tokens` in tokenizers.py. Some exports (the
        # `aina-translator-*` family) spell the pad token `<blank>` instead of
        # opus-mt's `<pad>`; without this, `MarianTokenizer`'s hardcoded
        # default raises `KeyError` on their vocab.
        "special_tokens_map": "special_tokens_map.json",
    },
    "m2m100": {
        "spm": "sentencepiece.bpe.model",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "special_tokens_map": "special_tokens_map.json",
        "vocab": "vocab.json",
        "added_tokens": "added_tokens.json",
    },
    "nllb": {
        "spm": "sentencepiece.bpe.model",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "special_tokens_map": "special_tokens_map.json",
        # Not optional where the repo has it. An NLLB entry registers no
        # `added_tokens.json`, so without this file the language block can
        # only be counted through `special_tokens_map.json`, and a fine-tune
        # that appends a language (`arn_Latn`, `arg_Latn`) makes that count
        # one short: the request lands on `<mask>`. `tokenizer.json` states
        # the ids - see `tokenizer_json_added_tokens` in tokenizers.py.
        "tokenizer_json": "tokenizer.json",
        # Recorded only when it sets `clean_up_tokenization_spaces` (see
        # `translate_entries`). IbRo-nllb sets it, and without it its
        # Asturian output keeps a space before every full stop and comma.
        # An export that leaves it false gains no side file, so a cache
        # already on disk stays complete.
        "tokenizer_config": "tokenizer_config.json",
    },
    # T5 (MADLAD): a single SentencePiece model with the `<2xx>` target tokens
    # baked in as ordinary pieces - nothing in special_tokens_map.json names
    # them, so there is no separate vocab/special-tokens file to record.
    "madlad": {
        "spm": "spiece.model",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "tokenizer_config": "tokenizer_config.json",
    },
    # T5/UMT5 instruct models: the same single-SentencePiece shape as MADLAD.
    # The instruction that selects the direction is prose on the model card,
    # not a file, so there is nothing extra to record here - see
    # `T5_PREFIX_MODELS`.
    "t5-prefix": {
        "spm": "spiece.model",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "tokenizer_config": "tokenizer_config.json",
        # Not optional. The SentencePiece model holds 32000 of these exports'
        # 32518 pieces, and the 518 it does not hold are the cuneiform signs
        # and the transliteration diacritics. Without this file every sign in
        # the input encodes to <unk> and the model answers the resulting
        # nonsense fluently - see `T5TextPrefixTokenizer`.
        "added_tokens": "added_tokens.json",
        "special_tokens_map": "special_tokens_map.json",
        # cuneiformBase-400m ships no SentencePiece model at all; its whole
        # vocabulary is here, and linguonnx reads it with its own Unigram
        # implementation rather than the `tokenizers` package.
        "tokenizer_json": "tokenizer.json",
    },
    # IndicTrans2: a custom HF architecture with separate source/target
    # SentencePiece models and BPE merge dictionaries - see `_arch`.
    "indictrans2": {
        "spm_src": "model.SRC",
        "spm_tgt": "model.TGT",
        "dict_src": "dict.SRC.json",
        "dict_tgt": "dict.TGT.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "tokenizer_config": "tokenizer_config.json",
    },
    # ProxectoNos' OpenNMT-py exports, shaped as Pegasus graphs (see `_arch`).
    # `bpe_code` is added per-entry in `translate_entries`, since its filename
    # is `{src}_35k.code` - it names the source language, not the pair.
    "opennmt-bpe": {
        "vocab": "onmt_vocab.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
    },
    # Softcatalà's exports, also shaped as Pegasus graphs but tokenized with a
    # `tokenizers`-library `tokenizer.json` instead of an OpenNMT BPE vocab
    # (see `_arch`).
    "pegasus-fast": {
        "tokenizer_json": "tokenizer.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "special_tokens_map": "special_tokens_map.json",
    },
    # A T5 trained on plain source text, tokenized from a `tokenizer.json`
    # (see `_arch`). `tokenizer_config.json` says whether decoding removes
    # the space before punctuation, as `transformers` does for this model.
    "t5-fast": {
        "tokenizer_json": "tokenizer.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "tokenizer_config": "tokenizer_config.json",
        "special_tokens_map": "special_tokens_map.json",
    },
    # mBART: NLLB's file shape. `tokenizer.json` states the language ids, so
    # they are read rather than counted, exactly as for NLLB.
    "mbart": {
        "spm": "sentencepiece.bpe.model",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "special_tokens_map": "special_tokens_map.json",
        "tokenizer_json": "tokenizer.json",
    },
    # A decoder-only export: one graph with its key/value cache, and a
    # `tokenizers`-library `tokenizer.json`. `tokenizer_config.json` is
    # required because it states `clean_up_tokenization_spaces`, which
    # changes the decoded text.
    "causal-lm": {
        "tokenizer_json": "tokenizer.json",
        "config": "config.json",
        "generation_config": "generation_config.json",
        "tokenizer_config": "tokenizer_config.json",
    },
}

#: Architectures whose inference pipeline this library does not implement yet,
#: and why. The entries they produce carry ``"runnable": false``, which keeps
#: them in the registry - listed, licensed, sized - while `can_translate`,
#: `route` and `available_languages` all agree that nothing can run them.
#: **Delete an architecture from this table when its pipeline lands**, re-run
#: this script, and the models start routing again with no code change in
#: `linguonnx/translate/graph.py`.
#:
#: Empty since the IndicTrans2 and OpenNMT-BPE pipelines landed in
#: `linguonnx/translate/preprocess.py`. Both were listed here; both now route.
UNRUNNABLE_ARCHS: Dict[str, str] = {}

#: Translators that are Python packages, not Hub repos. The crawl cannot find
#: them, so :func:`main` adds them to every generated registry, and
#: :func:`merge_preserving` keeps them like any other generated entry. The
#: ``callable`` names the line translator; ``extra`` names the linguonnx extra
#: that installs its package, which `entry_runnability` quotes when the
#: package is missing.
RULE_BASED_MODELS: Dict[str, Dict] = {
    "desacordo-pt-PT": {
        "model_id": "desacordo-pt-PT",
        "arch": "rules",
        "pair": ["pt", "pt-PT"],
        "callable": "desacordo_ortografico:convert_vocabulary",
        "callable_args": {"source": "pt-BR", "target": "pt-PT"},
        "extra": "rules",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "size_mb": 0,
        "notes": ("Word converter from Brazilian to European Portuguese "
                  "(TigreGotico/desacordo_ortografico). It runs after a "
                  "model that writes mixed or Brazilian Portuguese, changes "
                  "the words that its cited pair table holds and keeps the "
                  "grammar. It has no reverse direction here."),
    },
    "desacordo-pt-BR": {
        "model_id": "desacordo-pt-BR",
        "arch": "rules",
        "pair": ["pt-PT", "pt-BR"],
        "callable": "desacordo_ortografico:convert_vocabulary",
        "callable_args": {"source": "pt-PT", "target": "pt-BR"},
        "extra": "rules",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "size_mb": 0,
        "notes": ("Word converter from European to Brazilian Portuguese "
                  "(TigreGotico/desacordo_ortografico). It serves only a "
                  "request from pt-PT to pt-BR, changes the words that its "
                  "cited pair table holds and keeps the grammar."),
    },
    "pt2barranquenho": {
        "model_id": "pt2barranquenho",
        "arch": "rules",
        "pair": ["pt", "ext-PT-x-barranco"],
        "callable": "pt2barranquenho:translate",
        "source_variety": "pt-PT",
        "extra": "rules",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "size_mb": 0,
        "notes": ("Rule-based European Portuguese -> Barranquenho translator "
                  "(TigreGotico/pt2barranquenho). It translates one line at "
                  "a time and keeps {slots}. It has no reverse direction."),
    },
    "pt2mirandese": {
        "model_id": "pt2mirandese",
        "arch": "rules",
        "pair": ["pt", "mwl"],
        "callable": "pt2mirandese:translate",
        "source_variety": "pt-PT",
        "extra": "rules",
        "license": "Apache-2.0 AND CC-BY-SA-4.0",
        "license_tier": "share-alike",
        "size_mb": 0,
        "notes": ("Rule-based European Portuguese -> Mirandese translator "
                  "(TigreGotico/pt2mirandese). The code is Apache-2.0; its "
                  "word lists include CC-BY-SA-4.0 data. It translates one "
                  "line at a time and keeps {slots}. It has no reverse "
                  "direction."),
    },
}

#: Architectures whose pre- or post-processing needs an optional linguonnx
#: extra. Each entry of such an architecture records the extra, and
#: `entry_runnability` refuses the entry when the extra is not installed.
ARCH_EXTRAS: Dict[str, str] = {
    "indictrans2": "indic",
    "opennmt-bpe": "opennmt",
    "pegasus-fast": "fast-tokenizers",
    "t5-fast": "fast-tokenizers",
    "causal-lm": "fast-tokenizers",
}

REQUIRED_SIDE_FILES: Dict[str, Tuple[str, ...]] = {
    "marian": ("source_spm", "target_spm", "vocab", "config"),
    "m2m100": ("spm", "config", "special_tokens_map", "vocab"),
    "nllb": ("spm", "config", "special_tokens_map"),
    "madlad": ("spm", "config"),
    "t5-prefix": ("config", "tokenizer_config"),
    "indictrans2": ("spm_src", "spm_tgt", "dict_src", "dict_tgt", "config"),
    "opennmt-bpe": ("vocab", "config", "bpe_code"),
    "pegasus-fast": ("tokenizer_json", "config"),
    "t5-fast": ("tokenizer_json", "config", "tokenizer_config"),
    "mbart": ("spm", "config", "special_tokens_map"),
    "causal-lm": ("tokenizer_json", "config", "tokenizer_config"),
}

GRAPHS: Dict[str, str] = {
    "encoder": "encoder_model.onnx",
    "decoder": "decoder_model.onnx",
    "decoder_with_past": "decoder_with_past_model.onnx",
}

#: A decoder-only export's one graph, per precision directory. `optimum`
#: names a quantized graph `model_quantized.onnx`. Neither name falls back
#: to the root copy: an int8 entry must never point at the fp32 graph.
CAUSAL_LM_GRAPHS: Dict[str, Tuple[str, ...]] = {
    "": ("model.onnx",),
    "int8/": ("model_quantized.onnx", "model.onnx"),
}


class SkipRepo(Exception):
    """This repo will not get a registry entry, and why."""


class GroupModel(Exception):
    """This Marian export covers a language *family*, not one pair.

    Raised by :func:`_marian_pair` when the repo name spells a side with an
    ISO 639-5 collection code (``itc``, ``sla``, ``gem``, ``roa``, ``bnt``,
    ...) or an IANA special code (``mul``). Such a repo has no pair to mint:
    the caller has to be able to name a real language, and the model has to be
    told which one with a ``>>xxx<<`` prefix token. See
    :func:`_marian_group_languages`, which reads that token set out of the
    export's own ``vocab.json``.
    """


#: Every key this script is allowed to own, and therefore the only keys a
#: re-sync may overwrite or **remove**. The removal half matters: a key the
#: generator stops emitting has to disappear from the committed JSON - once
#: an architecture's pipeline lands, its ``runnable``/``unrunnable_reason``
#: pair is dropped from :data:`UNRUNNABLE_ARCHS` and both keys must leave
#: every entry - so a merge that preserved *everything* would make a stale
#: key immortal and invisible.
#:
#: This is deliberately a positive rule - "the generator owns this list,
#: a human owns the rest" - and not the blocklist it replaces. A blocklist
#: of human-owned keys fails silently once: the day someone curates a field
#: nobody remembered to add to it, the next crawl deletes the work with
#: nothing on stderr. An allow-list of generated keys fails the other way,
#: which is the safe way: an undeclared field is kept.
#:
#: :func:`_assert_generated_keys_declared` refuses to run if the generator
#: emits a key that is not listed here, so adding a derived field is a
#: deliberate act rather than an accident that starts eating curated data.
GENERATED_KEYS: FrozenSet[str] = frozenset({
    # shared / all architectures
    "arch", "base_model", "extra_files", "graphs", "hf_repo", "license",
    "license_tier", "license_note", "model_id", "precision", "provenance_org",
    "release_date", "revision", "side_files", "size_mb",
    # language coverage, read out of each export's own tokenizer files
    "languages", "native_codes", "pair", "src_languages", "tgt_languages",
    "target_token", "target_token_template", "regional_target_tokens",
    # the per-direction instruction strings of an instruction-prefixed T5,
    # emitted from `T5_PREFIX_MODELS` and read by `T5TextPrefixPipeline`
    "prefix_templates",
    # the prompt of a decoder-only translator, emitted from `CAUSAL_LM_MODELS`
    # and read by `PromptPipeline`
    "prompt_template",
    # the exact directed edges of a model that is neither a pair, a clique nor
    # a source/target split, stated in a MULTILINGUAL_LANGUAGE_OVERRIDES entry
    "directions",
    # rule-based translators (`RULE_BASED_MODELS`), and architectures that
    # need an optional extra (`ARCH_EXTRAS`)
    "callable", "callable_args", "extra", "source_variety",
    # LID
    "engine", "loss", "num_labels", "onnx_file",
    # emitted together whenever `arch in UNRUNNABLE_ARCHS`, and consumed as a
    # live contract by `linguonnx/translate/graph.py`. The dict is empty
    # today, which is exactly why these have to be declared now: repopulating
    # it is a one-line maintenance act, and an undeclared key aborts the sync
    # *after* a 280-repo crawl has already rewritten skipped.json.
    "runnable", "unrunnable_reason",
    # prose default, overridden by a curated note - see HUMAN_OWNED_KEYS
    "notes",
})

#: Keys a human wins outright: if the committed registry already carries one,
#: it survives a re-sync even when the generator emits a competing value.
#:
#: ``notes`` is here because the generator only ever writes a *default*
#: one-line description ("M2M100-418M fine-tune, Ghomala -> French."), while
#: the committed note may carry a measured caveat that no Hub crawl can
#: rediscover ("6 of 100 in-domain sentences end in a phrase loop"). Leaving
#: ``notes`` as plain generator-owned is what destroyed 22 entries' caveats:
#: the old merge only kept a human key when the generator emitted *nothing*
#: for it, and for these entries it always emits something.
#:
#: ``quality`` (chrF-vs-FLORES-reference measurements, see
#: :mod:`linguonnx.translate.quality`) is not in :data:`GENERATED_KEYS` at
#: all - a file listing cannot produce a chrF number - so it would survive on
#: the allow-list rule alone. It is named here as well to state the intent.
#:
#: ``language_flags`` is the same case and is named for the same reason. It
#: records that a model advertises a language and answers in a different one
#: - ``madlad400-3b-mt`` returns Russian for Chuvash - which is an
#: observation someone made by reading output, and no crawl of the Hub can
#: rediscover it. Naming it here also keeps it out of the "in neither list"
#: notice, so a curated flag reads as curated rather than as a suspected
#: typo. If the generator ever learns to emit a flag (it cannot today), the
#: committed one still wins and the disagreement is reported.
#:
#: The generator is not silenced, only outvoted: :func:`merge_preserving`
#: reports every entry where its value disagrees with the committed one, so
#: "the model card genuinely changed upstream" still reaches a reviewer
#: instead of being applied behind their back.
HUMAN_OWNED_KEYS: Tuple[str, ...] = ("notes", "quality", "language_flags")


def _assert_generated_keys_declared(registry: Dict[str, dict]) -> None:
    """Refuse to write a field the allow-list has never heard of.

    Under the positive rule an undeclared generated key is preserved from the
    previous run forever - the merge cannot tell it apart from curated data.
    Failing here turns that into a one-line fix (add the key to
    :data:`GENERATED_KEYS`) instead of a field that quietly stops updating.
    """
    undeclared = sorted({k for entry in registry.values() for k in entry}
                        - GENERATED_KEYS)
    if undeclared:
        raise RuntimeError(
            f"the generator emits {undeclared} which is not in "
            f"GENERATED_KEYS; declare it there (or in HUMAN_OWNED_KEYS if a "
            f"human curates it) before writing the registry")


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


def list_repos() -> List[dict]:
    return _get_json(f"{HF_API}?author={AUTHOR}&limit=1000")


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


# ---------------------------------------------------------------------------
# Shared parsing
# ---------------------------------------------------------------------------

_LICENSE_BODY_RE = re.compile(r"[Ll]icen[cs]e:?\**\s*[`\"]?([A-Za-z0-9.\-]+)")
_BASE_MODEL_RE = re.compile(r"Helsinki-NLP/([A-Za-z0-9._\-]+)")
_TARGET_TOKEN_RE = re.compile(r">>(\w+)<<")


def _license_of(detail: dict, readme: str,
                model_id: Optional[str] = None) -> str:
    """Licence id, from card metadata first and the README body second.

    :data:`UNREDISTRIBUTABLE` comes before both: it records terms read from
    the upstream source, which the export's own card does not carry.
    """
    if model_id in UNREDISTRIBUTABLE:
        raise SkipRepo(UNREDISTRIBUTABLE[model_id])
    raw = (detail.get("cardData") or {}).get("license")
    if not raw:
        match = _LICENSE_BODY_RE.search(readme)
        raw = match.group(1) if match else None
    if not raw:
        raise SkipRepo("no licence in cardData or README")
    key = str(raw).strip().lower()
    if key not in LICENSE_DISPLAY:
        raise SkipRepo(f"unrecognised licence {raw!r}")
    return LICENSE_DISPLAY[key]


def _files_of(detail: dict) -> Dict[str, int]:
    return {s["rfilename"]: int(s.get("size") or 0)
            for s in detail.get("siblings", [])}


def _resolve(files: Dict[str, int], prefix: str, name: str) -> Optional[str]:
    """``int8/vocab.json`` if the variant ships one, else the root copy.

    Several int8 subdirectories carry only the graphs, and share the root
    tokenizer files. Both layouts have to produce a working entry.
    """
    if prefix and (prefix + name) in files:
        return prefix + name
    return name if name in files else None


def _with_external_data(files: Dict[str, int], paths: Iterable[str]) -> List[str]:
    """``*.onnx_data`` blobs for the given graphs.

    They are never opened by name; ONNX Runtime finds them by relative path
    next to the graph, so they only have to be fetched, not keyed.
    """
    extra = []
    for path in paths:
        blob = path + "_data"
        if blob in files:
            extra.append(blob)
    return sorted(extra)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _is_causal_lm(config: Optional[dict]) -> bool:
    architectures = (config or {}).get("architectures") or ()
    return any(str(name).endswith("ForCausalLM") for name in architectures)


def classify(files: Dict[str, int],
             config: Optional[dict] = None) -> Optional[str]:
    """``"lid"``, ``"translate"`` or None for a repo we do not index.

    ``config`` is the Hub's summary of the repo's ``config.json``. It tells a
    decoder-only translator (``GemmaForCausalLM``) from a sequence
    classifier: both ship one ``model.onnx``, a ``config.json`` and a
    ``tokenizer.json``.
    """
    if "labels.json" in files and any(f.endswith("_hash.py") for f in files):
        return "lid"
    if "encoder_model.onnx" in files:
        return "translate"
    if "model.onnx" in files and _is_causal_lm(config):
        return "translate"
    # A transformer sequence-classification export (an XLM-R or BERT
    # language classifier such as AfroLID) ships one ONNX graph, its
    # `config.json` with `id2label`, and a tokenizer, but none of the fastText
    # side files. `lid_entries` registers it for the `transformer-onnx`
    # engine or raises a `SkipRepo` that names why not, so a repo of this
    # shape always lands in the registry or in `skipped.json` (`classify`
    # returning `None` would drop it from both without a trace).
    if "model.onnx" in files and "config.json" in files and \
            "labels.json" not in files and \
            ("tokenizer.json" in files or "vocab.txt" in files):
        return "lid"
    return None


#: IndicTrans2's fixed 22-language + English tag set. Not recoverable from the
#: export's own files - `config.json` carries vocab sizes, not a language
#: list, and the custom tokenizer ships no `special_tokens_map.json` for the
#: two directional variants. Read from the model's own published card:
#: https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M
INDICTRANS2_TAGS: Tuple[str, ...] = (
    "asm_Beng", "ben_Beng", "brx_Deva", "doi_Deva", "eng_Latn", "gom_Deva",
    "guj_Gujr", "hin_Deva", "kan_Knda", "kas_Arab", "kas_Deva", "mai_Deva",
    "mal_Mlym", "mar_Deva", "mni_Beng", "mni_Mtei", "npi_Deva", "ory_Orya",
    "pan_Guru", "san_Deva", "sat_Olck", "snd_Arab", "snd_Deva", "tam_Taml",
    "tel_Telu", "urd_Arab",
)
_INDICTRANS2_INDIC_TAGS = tuple(t for t in INDICTRANS2_TAGS if t != "eng_Latn")

#: model id suffix -> (src tags, tgt tags). `indic-indic` is symmetric: both
#: sides are the 22 Indic tags, English excluded from either side, because the
#: distilled indic-indic checkpoint was never trained on English at all.
INDICTRANS2_DIRECTIONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "indictrans2-en-indic": (("eng_Latn",), _INDICTRANS2_INDIC_TAGS),
    "indictrans2-indic-en": (_INDICTRANS2_INDIC_TAGS, ("eng_Latn",)),
    "indictrans2-indic-indic": (_INDICTRANS2_INDIC_TAGS, _INDICTRANS2_INDIC_TAGS),
}

#: `<2xx>` / `>>xx<<` target-selector tokens, shared by MADLAD (T5, SentencePiece
#: pieces) and a multilingual Marian export like liv4ever-mt (plain vocab.json
#: keys). Both spell it `<2code>`; opus-mt group models spell it `>>code<<`
#: instead (see `_TARGET_TOKEN_RE`). The suffix may be a numeric UN M.49
#: region, as in `<2es_419>`.
_PREFIX_TARGET_TOKEN_RE = re.compile(r"^<2([A-Za-z]{2,3}(?:_[A-Za-z0-9]+)?)>$")

#: The opus-mt spelling of the same idea: `>>por<<`, `>>lat_Latn<<`. Used to
#: read a *group* model's real target inventory out of its own vocab.json.
_GROUP_TARGET_TOKEN_RE = re.compile(r"^>>([A-Za-z]{2,3}(?:_[A-Za-z]{4})?)<<$")

#: Hand-verified: retired ISO 639-3 codes that collapse onto the same BCP-47
#: tag as their replacement, where `is_registered_subtag` cannot tell them
#: apart (the IANA data behind it carries only the 2-letter subtag once one
#: exists, so a 3-letter retired code and its 3-letter replacement are
#: equally "unregistered" to it - see `_marian_group_languages`'s `rank`).
#: `mol` -> `ron`: confirmed on `opus-mt-tc-big-itc-itc-onnx`, whose own
#: vocabulary carries both tokens - sending it `>>mol<<` for a `ro` request
#: returned fluent Spanish, not Romanian.
_RETIRED_SUBTAGS: Tuple[str, ...] = ("mol",)

#: MADLAD's vocabulary also carries a handful of bare ISO-3166 REGION tokens
#: (`<2CA>`, `<2IR>`, `<2NL>`, `<2RU>`, `<2ZW>`). They match the target-token
#: shape but name a country, not a language, so claiming them as coverage
#: would advertise translation into "Zimbabwe". Language subtags are
#: lowercase by convention; an all-uppercase 2-letter code is a region.
_REGION_ONLY_TOKEN_RE = re.compile(r"^[A-Z]{2}$")


#: Instruction-prefixed T5 models: the target is chosen by a natural-language
#: sentence prepended to the input, not by a `<2xx>` piece. MADLAD and these
#: models both tag their graph `t5` and both ship a lone `spiece.model`, so no
#: file-shape test can separate them - the instruction strings are prose on the
#: model card, not anything crawlable. Hence a hand-maintained table, keyed by
#: model id, in the same spirit as `BILINGUAL_FINETUNES`.
#:
#: The instruction is quoted verbatim from each card's own "Instructions"
#: list, and the card's usage snippet joins it to the text as
#: ``prompt + input_text`` with ``prompt`` ending in ``": "``. A prefix the
#: model was not trained on does not raise - it translates in whatever
#: direction the model guesses - so these strings are copied, never derived.
#:
#: Note the deliberate asymmetry: the transliteration directions are spelled
#: "Akkadian simple transliteration to English" one way and "English to simple
#: Akkadian transliteration" the other. That is the card's wording, not a
#: typo, and it is why each direction is stored rather than generated from a
#: `{src}`/`{tgt}` template.
#:
#: The cuneiform -> transliteration instruction is registered alongside the
#: translation ones, because `akk` and `akk-Latn` are separate nodes and a
#: route between them that the model can actually serve is better than one the
#: router offers and the pipeline refuses. The reverse edge is *not*
#: registered: these two cards define no instruction for it (the author's
#: later cuneiformBase-400m does), so `akk-Latn -> akk` is genuinely absent
#: and `Capability.directions` keeps the router from claiming it. The
#: missing-sign task is infilling, not translation, and is not registered at
#: all.
#:
#: This is neural transliteration, and it is not a substitute for a
#: deterministic sign mapping - which is scriptconv's job, not a registry
#: entry's.
#: `akk` is the cuneiform node - `Xsux` is Akkadian's likely script, so
#: `normalize_tag("akk_Xsux") == "akk"` - and `akk-Latn` is the Latin
#: transliteration, which survives normalisation as its own node.
T5_PREFIX_MODELS: Dict[str, dict] = {
    "AKK-60m": {
        "languages": ["akk", "akk-Latn", "en"],
        "prefix_templates": {
            "akk>en": "Translate Akkadian cuneiform to English",
            "en>akk": "Translate English to Akkadian cuneiform",
            "akk-Latn>en": "Translate Akkadian simple transliteration to English",
            "en>akk-Latn": "Translate English to simple Akkadian transliteration",
            "akk>akk-Latn": "Transliterate Akkadian cuneiform to simple Latin Characters",
        },
        "notes": ("Instruction-prefixed t5-small finetune (Thalesian), trained "
                  "on the Akkademia project's Akkadian corpus plus CDLI "
                  "Akkadian. `akk` is cuneiform signs, `akk-Latn` is the "
                  "'simple' transliteration - the card also defines 'grouped' "
                  "and 'complex' transliteration notations, which are the same "
                  "language in a different convention and are not separate "
                  "registry nodes."),
    },
    "cuneiformBase-400m": {
        # Two written forms per ancient language. The bare tag is the likely
        # script that linguatag gives (Xsux for akk and hit, Linb for gmy), and
        # `-Latn` is the transliteration. linguatag knows no script for
        # Sumerian, so its bare tag is the transliteration and `sux-Xsux` the
        # cuneiform.
        "languages": ["akk", "akk-Latn", "sux", "sux-Xsux", "hit-Latn",
                      "gmy-Latn", "gmy", "en", "de"],
        "prefix_templates": {
            "akk>en": "Translate Akkadian cuneiform to English",
            "akk-Latn>en": "Translate Akkadian transliteration to English",
            "en>akk": "Translate English to Akkadian cuneiform",
            "en>akk-Latn": "Translate English to Akkadian transliteration",
            "akk>akk-Latn": "Transliterate Akkadian cuneiform to Latin characters",
            "akk-Latn>akk": "Convert transliterated Latin characters to Akkadian cuneiform",
            "sux-Xsux>en": "Translate Sumerian cuneiform to English",
            "sux>en": "Translate Sumerian transliteration to English",
            "en>sux-Xsux": "Translate English to Sumerian cuneiform",
            "en>sux": "Translate English to Sumerian transliteration",
            "sux-Xsux>sux": "Transliterate Sumerian cuneiform to Latin characters",
            "sux>sux-Xsux": "Convert transliterated Latin characters to Sumerian cuneiform",
            "hit-Latn>en": "Translate Hittite transliteration to English",
            "hit-Latn>de": "Translate Hittite transliteration to German",
            "en>hit-Latn": "Translate English to Hittite transliteration",
            "de>hit-Latn": "Translate German to Hittite transliteration",
            "gmy>en": "Translate Linear B cuneiform to English",
            "gmy-Latn>en": "Translate Linear B transliteration to English",
            "en>gmy": "Translate English to Linear B cuneiform",
            "en>gmy-Latn": "Translate English to Linear B transliteration",
            "gmy>gmy-Latn": "Transliterate Linear B cuneiform to Latin characters",
            "gmy-Latn>gmy": "Convert transliterated Latin characters to Linear B cuneiform",
        },
        "notes": ("Instruction-prefixed umt5-base finetune (Thalesian) over "
                  "CDLI, the Akkademia project, HPM and published Linear B "
                  "resources. Hittite is carried in transliteration only - "
                  "the card defines no instruction for Hittite cuneiform. "
                  "The card's 'simple' and 'complex' transliteration "
                  "notations are the same languages in different conventions "
                  "and are not separate nodes. Elamite is in the training "
                  "data but has no published evaluation and no documented "
                  "instruction, so it is not claimed. Scores lower on "
                  "Akkadian than the author's Akkadian-only AKK_300m."),
    },
    "AKK_300m": {
        "languages": ["akk", "akk-Latn", "en"],
        "prefix_templates": {
            "akk>en": "Translate Akkadian cuneiform to English",
            "en>akk": "Translate English to Akkadian cuneiform",
            "akk-Latn>en": "Translate Akkadian simple transliteration to English",
            "en>akk-Latn": "Translate English to simple Akkadian transliteration",
            "akk>akk-Latn": "Transliterate Akkadian cuneiform to simple Latin Characters",
        },
        "notes": ("Instruction-prefixed umt5 finetune (Thalesian) over the same "
                  "corpora as AKK-60m. Scores higher on Akkadian than the "
                  "author's later multi-script cuneiformBase-400m."),
    },
}


def _arch(detail: dict, files: Dict[str, int],
          model_id: Optional[str] = None) -> str:
    """``config.model_type`` proposes an architecture; the tokenizer files
    actually shipped confirm or override it.

    ``model_type`` alone is not trustworthy: it names the *graph's* Hub
    library tag, not what the export actually tokenizes with. The
    `aina-translator-ca-*` family tags its graph `m2m_100` but ships a dual
    `source.spm` + `target.spm` + `vocab.json` - the Marian tokenizer's shape,
    never M2M100's (M2M100 has one merged `sentencepiece.bpe.model` and no
    per-side SPMs at all). Any repo shipping that dual-SPM pair is Marian,
    regardless of its declared `model_type` - see the `_KNOWN_ARCH_MISMATCH`
    docstring for how this was confirmed on the actual Hub artifacts.
    """
    if _is_causal_lm(detail.get("config")):
        if model_id in CAUSAL_LM_MODELS:
            return "causal-lm"
        raise SkipRepo(
            "decoder-only export but the repo is not in CAUSAL_LM_MODELS: the "
            "prompt that selects a translation direction is prose on the "
            "model card, not anything readable from the artifacts")
    dual_spm = "source.spm" in files and "target.spm" in files
    if dual_spm and "vocab.json" in files:
        return "marian"
    model_type = (detail.get("config") or {}).get("model_type", "")
    if model_type == "marian":
        return "marian"
    if model_type in ("t5", "umt5"):
        # `t5` fans out. MADLAD selects its target with a `<2xx>` piece from
        # its own vocabulary; the instruction-prefixed models in
        # `T5_PREFIX_MODELS` select it with a sentence. Both ship a lone
        # `spiece.model`, so the artifacts cannot tell them apart and the
        # model id has to. `umt5` is only ever the instruction-prefixed shape
        # today - nothing else in the registry maps it - and it tokenizes and
        # decodes exactly like `t5`, its per-layer relative attention bias
        # being internal to the exported graph.
        if model_id in T5_PREFIX_MODELS:
            return "t5-prefix"
        if model_type == "umt5":
            raise SkipRepo(
                "model_type=umt5 but the repo is not in T5_PREFIX_MODELS: the "
                "instruction strings that select a translation direction are "
                "prose on the model card, not anything readable from the "
                "artifacts, and guessing one silently translates in whatever "
                "direction the model prefers")
        if "spiece.model" not in files and "tokenizer.json" in files:
            # Not MADLAD, whose `<2xx>` pieces live in `spiece.model`: a T5
            # fine-tune with a `tokenizers`-library vocabulary and no prefix
            # on the input. Nothing in the export names its languages, so
            # it is registered only with a curated entry.
            if model_id in MULTILINGUAL_LANGUAGE_OVERRIDES:
                return "t5-fast"
            raise SkipRepo(
                "model_type=t5 with a tokenizer.json and no spiece.model: "
                "not MADLAD, and the export names no languages; add a "
                f"MULTILINGUAL_LANGUAGE_OVERRIDES entry for {model_id!r}")
        return "madlad"
    if model_type == "IndicTrans":
        return "indictrans2"
    if model_type == "pegasus":
        # ProxectoNos' OpenNMT-BPE exports (`nos-mt-*` ships `nos_vocab.json`
        # + `source.bpe`; `nos-coda_iacobus-*` ships `onmt_vocab.json` +
        # `<src>_35k.code` - see the per-entry handling in
        # `translate_entries`) and Softcatalà's SentencePiece
        # (`tokenizer.json`, HF-fast-tokenizer-shaped) exports both tag their
        # graph `pegasus`. Only the former ships a `.bpe`/`.code` merge table;
        # the latter (`translate-eus-cat`, `translate-oci-cat`) ships a
        # `tokenizer.json` instead - a third tokenizer shape this library
        # does not implement a loader for yet (see `_KNOWN_ARCH_MISMATCH`) -
        # do not guess opennmt-bpe onto it.
        if "onmt_vocab.json" in files or "nos_vocab.json" in files:
            return "opennmt-bpe"
        if "tokenizer.json" in files:
            return "pegasus-fast"
        raise SkipRepo(
            "model_type=pegasus but neither an OpenNMT-BPE vocab file nor a "
            "tokenizer.json: an unrecognised tokenizer shape under this "
            "model_type")
    if model_type == "mbart":
        # mBART ships the same lone `sentencepiece.bpe.model` +
        # `special_tokens_map.json` shape as NLLB, so falling through to the
        # `vocab.json`-absent branch below would mislabel it "nllb". The two
        # differ where it matters: mBART puts the source tag *after* `</s>`
        # and starts the decoder on the target tag, and it spells its codes
        # `vi_VN`/`en_XX`.
        return "mbart"
    # M2M100 and NLLB share `model_type: m2m_100`; the tokenizer tells them
    # apart. M2M100 ships a vocab.json and reads ids from it; NLLB has none and
    # uses fairseq's sp_id + 1 offset instead.
    if "vocab.json" in files:
        return "m2m100"
    return "nllb"


# ---------------------------------------------------------------------------
# Translation entries
# ---------------------------------------------------------------------------

def _non_opus_marian_pair(repo_name: str, detail: dict
                          ) -> Tuple[List[str], Optional[str], Optional[str]]:
    """A bilingual Marian export that is not from the OPUS-MT project.

    ``mt-hitz-es-eu-onnx`` (HiTZ's Spanish -> Basque model) is a plain
    single-pair Marian with a properly filled card, so there is no group-model
    ambiguity and no prefix token. The pair still is not *taken* from the repo
    name: the name proposes it and ``cardData.language`` has to agree, as a
    set. A name and a card that disagree mean nobody actually knows which
    direction the weights run, and that is a skip.
    """
    from linguonnx.detect.labels import tag_scope

    card = detail.get("cardData") or {}
    declared = [str(code) for code in (card.get("language") or [])]
    stem = repo_name[:-len("-onnx")] if repo_name.endswith("-onnx") else repo_name
    parts = stem.split("-")
    if len(parts) < 2:
        raise SkipRepo(f"cannot read a language pair from {repo_name!r}")
    src, tgt = parts[-2], parts[-1]
    # Same rule as in `_marian_pair`: a family code is never a pair side.
    for side, code in (("source", src), ("target", tgt)):
        scope = tag_scope(code)
        if scope is not None:
            raise GroupModel(
                f"{repo_name!r} names a {scope} code {code!r} on the {side} "
                f"side: a language family, not a language")
    if len(declared) != 2:
        raise SkipRepo(
            f"cannot read a language pair from the repo name {repo_name!r} and "
            f"the card declares {len(declared)} languages")
    if {src, tgt} != set(declared):
        raise SkipRepo(
            f"repo name {repo_name!r} says {src}->{tgt} but the card declares "
            f"{declared}; refusing to guess the direction")
    base = card.get("base_model")
    if not base:
        raise SkipRepo("no base_model in the card to verify the pair against")
    return [src, tgt], str(base), None


def _marian_pair(repo_name: str, readme: str, detail: dict
                 ) -> Tuple[List[str], Optional[str], Optional[str]]:
    """``(pair, base_model, target_token)`` for one Marian export.

    The repo name gives the intended pair; the base model named in the card
    says whether the export is actually that pair or a slice of a group model.
    Disagreement on the *target* side means a prefix token is mandatory.
    """
    match = re.fullmatch(r"opus-mt-([a-z]{2,3})-([a-z]{2,3})-onnx", repo_name)
    if not match:
        return _non_opus_marian_pair(repo_name, detail)
    src, tgt = match.group(1), match.group(2)

    # `opus-mt-([a-z]{2,3})-([a-z]{2,3})-onnx` matches every ISO 639-5
    # *collection* code as readily as a language: `itc`, `sla`, `roa`, `gem`,
    # `bnt`, `dra`, `cpf`, `bat`, and IANA's special `mul`. Minting
    # `pair: ["itc", "itc"]` from one of those publishes an edge no caller can
    # ask for (nobody translates "into Italic"), hides the mandatory `>>xxx<<`
    # target token (the `base_tgt != tgt` test below cannot fire when both
    # sides are the same collection code), and slips past the multi-target
    # safety net in `entry_runnability`, which only refuses a Marian entry
    # that has *no* pair. So a collection code is never a pair side.
    from linguonnx.detect.labels import tag_scope
    for side, code in (("source", src), ("target", tgt)):
        scope = tag_scope(code)
        if scope is not None:
            raise GroupModel(
                f"{repo_name!r} names a {scope} code {code!r} on the {side} "
                f"side: a language family, not a language")

    base_match = _BASE_MODEL_RE.search(readme)
    if not base_match:
        raise SkipRepo("no Helsinki-NLP base model named in the card")
    base = base_match.group(1)

    # Strip the `tc-big` marker: a bigger model for the very same pair.
    stem = base[len("opus-mt-"):] if base.startswith("opus-mt-") else base
    stem = stem[len("tc-big-"):] if stem.startswith("tc-big-") else stem
    parts = stem.split("-")
    if len(parts) != 2:
        raise SkipRepo(f"cannot parse base model {base!r}")
    base_src, base_tgt = parts

    token = None
    if base_tgt != tgt:
        # Multi-target group model: the target is chosen by a prefix token, and
        # is wrong by default. Only the card can tell us which token.
        tokens = sorted(set(_TARGET_TOKEN_RE.findall(readme)))
        if len(tokens) != 1:
            raise SkipRepo(
                f"base model {base!r} is multi-target for {src}->{tgt} but the "
                f"card shows {len(tokens)} target tokens; refusing to guess")
        token = f">>{tokens[0]}<<"
    # base_src != src is a multi-*source* group model (e.g. ROMANCE-en). The
    # source is inferred from the text, so the pair claim still holds as-is.
    return [src, tgt], base, token


def _pair_target_token(repo_id: str, files: Sequence[str], tgt: str
                       ) -> str | None:
    """The ``>>xxx<<`` token a *pair* export still needs, or ``None``.

    `_marian_pair` asks for a token only when the card's base model names a
    different target than the repo name does. That test cannot see a pair
    whose single target language has several varieties in one model:
    `Helsinki-NLP/opus-mt-en-ar` is named `en-ar`, so the test is quiet, and
    its vocabulary carries `>>ara<<`, `>>ara_Latn<<`, `>>arq<<`,
    `>>arq_Latn<<` and `>>arz<<`. With no token, "cancel the alarm" comes
    back as the single word "this"; with `>>ara<<` it is correct.

    The export's own vocabulary is read, and a token is recorded only when
    exactly one of its tokens *is* the target. A script subtag that is the
    language's default script names the same thing as no script, so
    `>>cmn<<` and `>>cmn_Hans<<` are two spellings of `zh`, and `en-zh`
    records nothing rather than a guess between them (`>>cmn<<` alone damages
    its output). A token in another script (`>>ara_Latn<<`) or of another
    language (`>>arq<<`, `>>pob<<`) is a different target and does not
    compete.
    """
    if "vocab.json" not in files:
        return None
    vocab = json.loads(raw_file(repo_id, "vocab.json"))
    matching = [match.group(1) for key in sorted(vocab)
                if (match := _GROUP_TARGET_TOKEN_RE.match(key))
                and _without_default_script(match.group(1)) == tgt]
    if len(matching) != 1:
        return None
    return f">>{matching[0]}<<"


def _pair_regional_target_tokens(repo_id: str, files: Sequence[str], tgt: str
                                 ) -> Dict[str, str]:
    """``{region tag: token}`` for the regional tokens in the export's vocab.

    Only a token whose region belongs to the pair's target language counts:
    `>>pob<<` is recorded for a `pt` pair and never for another language.
    """
    from linguonnx.detect.labels import REGIONAL_LABELS

    if "vocab.json" not in files:
        return {}
    vocab = json.loads(raw_file(repo_id, "vocab.json"))
    return {tag: f">>{body}<<" for body, tag in REGIONAL_LABELS.items()
            if tag.split("-")[0] == tgt and f">>{body}<<" in vocab}


def _without_default_script(raw: str) -> str:
    """``raw`` as BCP-47, minus a script subtag that is the language's likely
    script, even for a language that ``to_bcp47`` keeps it for: ``cmn_Hans``
    is ``zh``."""
    from linguatag import likely_script

    from linguonnx.detect.labels import to_bcp47

    tag = to_bcp47(raw)
    base, _, script = tag.partition("-")
    return base if script and likely_script(base) == script else tag


def _declared_languages(detail: dict) -> Optional[List[str]]:
    """``cardData.language`` normalised, or None when the card names no languages.

    ``None`` means "the card makes no concrete claim": either there is no
    ``language`` key, or it is the ``["multilingual"]`` placeholder a general
    model uses. Anything else is a list of real languages the publisher wrote
    down, and this script treats it as an upper bound.
    """
    from linguonnx.detect.labels import to_bcp47

    raw = (detail.get("cardData") or {}).get("language")
    if not isinstance(raw, list) or not raw or "multilingual" in raw:
        return None
    declared = []
    for code in raw:
        try:
            declared.append(to_bcp47(str(code)))
        except Exception:
            declared.append(str(code))
    return declared


def _assert_declared_covers(detail: dict, model_id: str,
                            languages: Sequence[str]) -> None:
    """Refuse to publish more coverage than the model's own card claims.

    A fine-tune keeps the whole base tokenizer, so ``special_tokens_map.json``
    still lists all 100 (or 202) languages long after the weights stopped
    being able to serve them. Two real examples, and why the test is a subset
    test rather than a count:

    - Masakhane's ``m2m100_418M_bbj_fr_rel_news_ft`` is a French <-> Ghomala'
      model wearing M2M100's full token inventory. Two declared languages.
    - TartuNLP's ``m2m100-418M-smugri`` is a Finno-Ugric fine-tune declaring
      ``en/et/fi/lv/liv/vro/sma/sme``. **Eight** declared languages - which
      sailed straight through the old "3 or fewer languages is a fine-tune"
      threshold and published a 104-language claim, including ``th -> sw``.

    A threshold cannot tell those apart from a general model; a subset test
    can. Anything the tokenizer lists and the card does not is coverage nobody
    has claimed, so the repo is skipped until a maintainer states the real set
    in :data:`MULTILINGUAL_LANGUAGE_OVERRIDES` (or the pair in
    :data:`BILINGUAL_FINETUNES`), in the model's own codes - which token a
    fine-tune reused for a language the base never had is not recoverable from
    the export.
    """
    declared = _declared_languages(detail)
    if declared is None:
        return
    extra = sorted(set(languages) - set(declared))
    if extra:
        raise SkipRepo(
            f"the card declares {len(declared)} languages "
            f"({'/'.join(declared)}) but the tokenizer lists {len(languages)}, "
            f"{len(extra)} of them unclaimed (e.g. {', '.join(extra[:5])}): a "
            f"fine-tune wearing its base's token inventory. Add a verified "
            f"MULTILINGUAL_LANGUAGE_OVERRIDES entry for {model_id!r} to "
            f"register it")


def _multilingual_languages(
        repo_id: str, files: Dict[str, int]) -> Tuple[List[str], Dict[str, str]]:
    """The model's covered set, from its own tokenizer metadata.

    ``additional_special_tokens`` in ``special_tokens_map.json`` is the list
    the model was actually built with - M2M100's ``__pt__``, NLLB's
    ``por_Latn``. Nothing is added to or removed from it here.

    Returns ``(codes, native_codes)``: the normalised BCP-47 tags the routing
    graph speaks, **and** the way back to the model's own spelling for every
    code that normalisation changed.

    That second value is the point. This used to return the normalised list
    alone and the native spelling was lost - ``to_bcp47('tl')`` is ``'fil'``,
    so the registry advertised ``fil`` for a model whose only Tagalog token is
    ``__tl__``. ``SpmSeq2SeqTokenizer`` was then handed that normalised list
    as if it were the model's own codes and counted through it: one
    substituted entry in the middle of M2M100-418M's 100 shifted 64 languages
    onto the next language's token, silently. Same defect class as the
    IndicTrans2 FLORES tags and the Masakhane ``__sw__`` reuse, same remedy.
    """
    if "special_tokens_map.json" not in files:
        raise SkipRepo("no special_tokens_map.json to read languages from")
    data = json.loads(raw_file(repo_id, "special_tokens_map.json"))
    tokens = data.get("additional_special_tokens") or []
    codes = []
    for token in tokens:
        code = token[2:-2] if token.startswith("__") and token.endswith("__") \
            else token
        if code and code != "<mask>":
            codes.append(code)
    if not codes:
        raise SkipRepo("special_tokens_map.json lists no language tokens")
    # NLLB spells its set in FLORES codes (``kea_Latn``); the router speaks
    # BCP-47, so a raw FLORES tag makes the language unreachable even though
    # the model covers it. Normalise, keeping the raw tag when it does not
    # resolve rather than dropping the language.
    from linguonnx.detect.labels import to_bcp47
    normalized = set()
    native: Dict[str, str] = {}
    for code in codes:
        try:
            tag = to_bcp47(code)
        except Exception:
            tag = code
        tag = tag or code
        normalized.add(tag)
        if tag != code:
            native[tag] = code
    kept = sorted(_without_families(normalized))
    return kept, {tag: code for tag, code in native.items() if tag in kept}


def _mbart_native_codes(repo_id: str, files: Dict[str, int],
                        pair: Sequence[str]) -> Dict[str, str]:
    """mBART's own token for each side of ``pair``: ``vi`` -> ``vi_VN``.

    mBART spells a language ``<language>_<XX>``. The part after the
    underscore is fairseq's naming, not a region claim - ``en_XX`` and
    ``es_XX`` name no region at all - so the language subtag before it is
    what is matched, and exactly one token in the export must carry it.
    """
    if "special_tokens_map.json" not in files:
        raise SkipRepo("no special_tokens_map.json to read mBART language "
                       "tokens from")
    data = json.loads(raw_file(repo_id, "special_tokens_map.json"))
    tokens = [t for t in data.get("additional_special_tokens") or []
              if isinstance(t, str)]
    native: Dict[str, str] = {}
    for code in pair:
        matches = [t for t in tokens if t.split("_", 1)[0] == code]
        if len(matches) != 1:
            raise SkipRepo(
                f"mBART export carries {len(matches)} language tokens for "
                f"{code!r} ({matches}); exactly one is needed to address it")
        native[code] = matches[0]
    return dict(sorted(native.items()))


def _without_families(codes: Iterable[str]) -> List[str]:
    """Drop the codes that name a language *family* or a placeholder.

    Model vocabularies carry them: MADLAD has a `<2ber>` piece for "Berber
    languages", opus-mt group vocabularies carry their own family token. They
    are real pieces, but no caller asks to translate into Berber-in-general
    and no output can honour it, so they are never published as coverage.
    """
    from linguonnx.detect.labels import tag_scope

    return sorted({code for code in codes if tag_scope(code) is None})


def _madlad_languages(repo_id: str, files: Dict[str, int]) -> Tuple[List[str], Dict[str, str]]:
    """MADLAD's target set, read off its own SentencePiece vocabulary.

    Every language MADLAD was trained on gets a `<2xx>` piece baked into the
    tokenizer at train time; there is no separate special-tokens list. This is
    a file-level fact, not a guess: `sentencepiece` loads the model straight
    from bytes (no temp file needed) and every piece is scanned.
    """
    import urllib.request
    import sentencepiece as spm

    if "spiece.model" not in files:
        raise SkipRepo("no spiece.model to read <2xx> target tokens from")
    # spiece.model is Git-LFS/xet backed: `/raw/main/` only returns the LFS
    # pointer text for a file this size, not the bytes. `/resolve/main/`
    # redirects to the real blob, so this goes through urllib (which follows
    # redirects) instead of the raw-file connection used for small text files.
    url = f"https://{HOST}/{repo_id}/resolve/main/spiece.model"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        blob = response.read()
    processor = spm.SentencePieceProcessor()
    processor.LoadFromSerializedProto(blob)
    codes = {
        match.group(1)
        for i in range(processor.get_piece_size())
        if (match := _PREFIX_TARGET_TOKEN_RE.match(processor.IdToPiece(i)))
        and not _REGION_ONLY_TOKEN_RE.match(match.group(1))
    }
    if not codes:
        raise SkipRepo("spiece.model has no <2xx> target-prefix pieces")
    return _madlad_tags(codes)


def _madlad_tags(codes: Iterable[str]) -> Tuple[List[str], Dict[str, str]]:
    """MADLAD's piece codes -> ``(BCP-47 tags, native_codes)``.

    MADLAD spells its vocabulary in the same FLORES-ish shape NLLB does
    ("ace_Arab", "zh_Hant"); normalise it through the same `to_bcp47` path
    `_multilingual_languages` already uses for NLLB, so the committed
    registry speaks one code system instead of forcing every reader (and
    `normalize_tag`) to reconcile two spellings of the same language.

    The piece keeps MADLAD's own spelling, so a tag whose spelling changed
    (`fr-CA` for `<2fr_CA>`, `sr-Latn` for `<2sh>`) records it in
    `native_codes`; `<2fr-CA>` is not a piece and the tokenizer refuses it.
    Where two pieces normalise to one tag (`crh`, `crh_Latn`), the piece
    spelled as the tag is the one sent.
    """
    codes = set(codes)
    from linguonnx.detect.labels import to_bcp47
    normalized = set()
    native: Dict[str, str] = {}
    for code in sorted(codes):
        try:
            tag = to_bcp47(code)
        except Exception:
            tag = code
        normalized.add(tag)
        if tag != code and tag not in codes:
            native[tag] = code
    kept = _without_families(normalized)
    return kept, {tag: code for tag, code in native.items() if tag in kept}


def _madlad_coverage(model_id: str, languages: List[str],
                     native_codes: Dict[str, str]) -> Dict:
    """Registry coverage of a MADLAD export, given its vocabulary languages
    and the pieces whose spelling differs from the tag.

    The base model covers its whole vocabulary. A fine-tune in
    `MADLAD_FINETUNES` covers what its card states, and every new piece it
    names must be in the vocabulary. A regional model reads every vocabulary
    language except its own targets.
    """
    spec = MADLAD_FINETUNES.get(model_id)
    if spec is None:
        return {"languages": languages, "native_codes": native_codes} \
            if native_codes else {"languages": languages}
    from linguonnx.detect.labels import to_bcp47
    targets = {to_bcp47(native) for native in spec["native_codes"].values()}
    absent = sorted(targets - set(languages))
    if absent:
        raise SkipRepo(f"spiece.model has no piece for {absent[0]}, which "
                       f"MADLAD_FINETUNES names for {model_id}")
    coverage = dict(spec)
    if "tgt_languages" in spec:
        coverage["src_languages"] = [code for code in languages if code not in targets]
    return coverage


def _marian_multilingual_languages(repo_id: str, files: Dict[str, int],
                                   model_id: str
                                   ) -> Tuple[List[str], Dict[str, str]]:
    """Codes (+ any hand-verified fix-up) for a `<2xx>`-prefix Marian export.

    liv4ever-mt is multilingual (en/et/lv/liv), not one dedicated pair, and
    picks its target the same way MADLAD does - a prefix token - just spelled
    out in a plain `vocab.json` instead of the SentencePiece model itself.
    """
    if "vocab.json" not in files:
        raise SkipRepo("no vocab.json to read <2xx> target tokens from")
    vocab = json.loads(raw_file(repo_id, "vocab.json"))
    codes = sorted({
        match.group(1) for key in vocab
        if (match := _PREFIX_TARGET_TOKEN_RE.match(key))
        and not _REGION_ONLY_TOKEN_RE.match(match.group(1))
    })
    if not codes:
        raise SkipRepo("vocab.json has no <2xx> target-prefix tokens")
    fixups = MARIAN_MULTILINGUAL_OVERRIDES.get(model_id, {}).get("code_fixups", {})
    codes = sorted({fixups.get(code, code) for code in codes})
    native_codes = {fixups[raw]: raw for raw in fixups}
    return codes, native_codes


#: Hand-verified: a `>>xxx<<` token that exists in a group model's vocabulary
#: but does not work - the model produces fluent text in a different
#: language instead of the one requested, the same silent failure this whole
#: mechanism exists to prevent. Vocabulary presence is necessary evidence of
#: coverage but not sufficient; this is where a spot-check disproved it.
#:
#: ``opus-mt-tc-big-itc-itc``: `>>kea<<` (Kabuverdianu) is a real, unshared
#: vocabulary token, but `pt -> kea` came back as fluent Spanish (confirmed
#: with GlotLID: `spa_Latn`, 0.999), not Kabuverdianu. Every other spot-check
#: on this checkpoint (`it -> fr/pt/ro`) came back correct and distinct, so
#: this looks like one under-trained token rather than a systemic problem -
#: but it is exactly the failure mode a caller cannot detect from the
#: registry alone, so `kea` is excluded rather than assumed to work along
#: with the other ~85 untested languages this entry still carries on the
#: same unverified-by-exhaustive-testing basis as the rest of the registry.
#: ``opus-mt-tc-big-en-zle``: `>>orv<<` and `>>orv_Cyrl<<` (Old East Slavic)
#: are real vocabulary tokens that produce **modern Russian**. Over five
#: English sources the two tokens returned byte-identical output to each
#: other 5/5, output byte-identical to `>>rus<<` 2/5, and modern Russian
#: with no Old East Slavic morphology on the other three ("Он написал
#: письмо своему брату", not "Онъ написа грамоту"); GlotLID reads every one
#: as `ru`. `>>bel<<`, `>>ukr<<` and `>>rue<<` on the same checkpoint were
#: distinct from `>>rus<<` 5/5. Same shape as `kea` below: the token exists,
#: the language does not come out.
_MARIAN_GROUP_EXCLUSIONS: Dict[str, Tuple[str, ...]] = {
    "opus-mt-tc-big-itc-itc": ("kea",),
    "opus-mt-tc-big-en-zle": ("orv", "orv_Cyrl"),
}


def _marian_group_languages(repo_id: str, files: Dict[str, int],
                            model_id: Optional[str] = None
                            ) -> Tuple[List[str], Dict[str, str]]:
    """Codes (+ native spellings) for a `>>xxx<<`-prefix Marian *group* model.

    ``opus-mt-itc-itc`` and its relatives translate any-to-any inside one
    language family, choosing the target with a ``>>ita<<``-style prefix token
    that has to be in the model's own vocabulary to work at all. So the
    vocabulary *is* the coverage claim - a language with no token cannot be
    selected, whatever the upstream card lists, and the export is often
    trimmed relative to that card.

    Returns the normalised BCP-47 codes plus the ``tag -> the model's own
    spelling`` map, because normalisation is lossy here in a way that matters:
    ``ita`` becomes ``it``, and sending the model ``>>it<<`` selects nothing.
    """
    if "vocab.json" not in files:
        raise SkipRepo("no vocab.json to read >>xxx<< target tokens from")
    vocab = json.loads(raw_file(repo_id, "vocab.json"))
    excluded = set(_MARIAN_GROUP_EXCLUSIONS.get(model_id or "", ()))
    raw_codes = sorted({
        match.group(1) for key in vocab
        if (match := _GROUP_TARGET_TOKEN_RE.match(key))
        and match.group(1) not in excluded
    })
    if not raw_codes:
        # No >>xxx<< tokens at all: not a defect, a *many-to-one* group model
        # (opus-mt-gmq-en, opus-mt-tc-big-zle-en, opus-mt-tc-big-cat_oci_spa-en
        # - Scandinavian/East-Slavic/Ibero-Romance all -> English). Nothing to
        # disambiguate, so there is no target token to read - the caller
        # (`_marian_group_entry`) is the one that knows what an empty result
        # means for its shape.
        return [], {}

    from linguonnx.detect.labels import (REGIONAL_LABELS, is_registered_subtag,
                                          tag_scope, to_bcp47)

    candidates: Dict[str, List[str]] = {}
    for raw in raw_codes:
        # A group vocabulary can itself carry a family token (`>>roa<<`).
        # It is a real vocabulary entry, but not a language anyone can ask
        # for, so it is not published as coverage.
        if tag_scope(raw) is not None:
            continue
        try:
            tag = to_bcp47(raw)
        except Exception:
            tag = raw
        candidates.setdefault(tag or raw, []).append(raw)
    if not candidates:
        raise SkipRepo("vocab.json's >>xxx<< tokens are all collection codes")

    def rank(raw: str) -> tuple:
        # Several tokens can collapse onto one tag: `>>mol<<`/`>>ron<<` are
        # both Romanian, `>>bul<<`/`>>bul_Latn<<` both Bulgarian. Prefer a
        # code IANA still registers (`mol` was withdrawn for `ron`) and an
        # unscripted one, so the token sent to the model is the live spelling.
        #
        # `is_registered_subtag` cannot actually settle `mol` vs `ron`: the
        # IANA data `language_data` ships only carries the 2-letter `ro`
        # entry, so both 3-letter codes are equally "unregistered" to it and
        # the tie falls through to alphabetical order - which picks `mol`,
        # the *retired* one, over `ron`. Confirmed empirically on
        # `opus-mt-tc-big-itc-itc-onnx`: sending its own `>>mol<<` for a `ro`
        # request came back as fluent Spanish, not Romanian - the exact
        # silent-wrong-target failure this whole table exists to prevent.
        # `_RETIRED_SUBTAG_PREFERENCE` is a small, hand-verified fixup for the
        # cases the automatic check cannot reach; `is_registered_subtag`
        # still wins whenever it actually knows the answer.
        return (raw in _RETIRED_SUBTAGS,
                not is_registered_subtag(raw), "_" in raw, raw)

    native: Dict[str, str] = {}
    for tag, raws in candidates.items():
        raw = min(raws, key=rank)
        if raw != tag:
            native[tag] = raw
    # A regional token (`>>pob<<`) is a target spelling of its language, not a
    # node: as one, `pt-BR` would route through this model instead of the
    # dedicated `pt` model that carries the same token.
    regional = set(REGIONAL_LABELS.values())
    return sorted(tag for tag in candidates if tag not in regional), native


#: Name infixes that sit between `opus-mt-` and the `<source>-<target>` sides.
_OPUS_INFIXES = ("tc-big-", "tc-base-", "tc-")


def _marian_group_source(name: str) -> Optional[str]:
    """The single source language of a `>>xxx<<` group model, or ``None``.

    A group export is named ``opus-mt[-tc-big]-<source>-<target>``. When the
    source side is one real language (``opus-mt-tc-big-en-zle``,
    ``opus-mt-en-gmq``, ``opus-mt-tc-big-en-cat_oci_spa``) the model is
    *directional*: it reads that language and writes whichever of its
    ``>>xxx<<`` targets it is asked for. When the source side is a collection
    code (``itc`` in ``opus-mt-tc-big-itc-itc``, ``gmw`` in
    ``opus-mt-tc-big-gmw-gmw``) or an underscore-joined macro-language name,
    the model reads the whole family and is any-to-any; this returns ``None``.

    The distinction cannot be read off ``vocab.json``: the ``>>xxx<<`` tokens
    describe the *target* side only, and an English-only encoder carries the
    same token set an any-to-any family model does.
    """
    from linguonnx.detect.labels import tag_scope, to_bcp47

    stem = name[:-len("-onnx")] if name.endswith("-onnx") else name
    if stem.startswith("opus-mt-"):
        stem = stem[len("opus-mt-"):]
    for infix in _OPUS_INFIXES:
        if stem.startswith(infix):
            stem = stem[len(infix):]
            break
    source, _, target = stem.partition("-")
    if not source or not target or "_" in source:
        return None
    if tag_scope(source) is not None:
        return None  # a family/collection code: any-to-any
    try:
        return to_bcp47(source)
    except Exception:
        return None


#: Below this share of the source tokeniser's pieces present in ``vocab.json``,
#: a Marian export cannot encode its own source language: every missing piece
#: becomes `<unk>`, and the decoder answers fluent nonsense rather than
#: raising. Verified against all 129 Helsinki-NLP base models this registry
#: names - 128 score above 0.99 and `opus-mt-tc-big-en-ko` scores 0.21, so a
#: 0.9 floor separates the broken export from every working one with a wide
#: margin.
_MARIAN_SOURCE_COVERAGE_FLOOR = 0.9


def _fetch_source_spm(repo_id: str) -> bytes:
    """``source.spm`` as bytes. LFS/xet-backed, so `/resolve/main/`, not `/raw/`."""
    import urllib.request

    url = f"https://{HOST}/{repo_id}/resolve/main/source.spm"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _marian_source_coverage(repo_id: str, files: Dict[str, int],
                            fetch=_fetch_source_spm) -> None:
    """Refuse a Marian export whose ``vocab.json`` cannot spell its source.

    Marian ids come from ``vocab.json``; the pieces come from ``source.spm``.
    Nothing upstream checks that the two agree, and
    ``Helsinki-NLP/opus-mt-tc-big-en-ko`` proves they sometimes do not. That
    model was trained with separate source and target vocabularies, and its
    ``vocab.json`` is the *target* (Korean) one, so 79% of the English source
    pieces have no id and become ``<unk>``. `transformers` produces the same
    broken ids from the same files. The export is fixed by publishing the
    source vocabulary as ``vocab.json`` and the target one as
    ``target_vocab.json``; until then the pair is not claimed.

    ``fetch`` is injectable so the decision - the coverage ratio and the floor
    it is held to - can be tested against synthetic exports without a network.
    """
    import sentencepiece as spm

    if "vocab.json" not in files or "source.spm" not in files:
        return
    try:
        vocab = set(json.loads(raw_file(repo_id, "vocab.json")))
        blob = fetch(repo_id)
    except SkipRepo:
        raise
    except Exception as err:
        # Every other failure mode in this script takes the SkipRepo path, and
        # a flaky Hub must not abort a whole sync from inside a *check*. The
        # repo is left out of the registry with the reason attached, which a
        # re-run resolves; a half-checked entry silently admitted would not be.
        raise SkipRepo(
            f"could not read source.spm/vocab.json to check that the export "
            f"can encode its own source language: {type(err).__name__}: {err}"
        ) from err
    processor = spm.SentencePieceProcessor()
    processor.LoadFromSerializedProto(blob)
    pieces = {processor.IdToPiece(i) for i in range(processor.get_piece_size())}
    if not pieces:
        return
    covered = len(pieces & vocab) / len(pieces)
    if covered < _MARIAN_SOURCE_COVERAGE_FLOOR:
        raise SkipRepo(
            f"vocab.json spells only {covered:.0%} of source.spm's pieces, so "
            f"the encoder reads most of its own source language as <unk> and "
            f"answers fluent nonsense (upstream export defect, reproduced "
            f"byte-for-byte with transformers)")


def _marian_group_entry(repo_id: str, name: str, files: Dict[str, int],
                        declared_langs: object, model_id: str) -> Dict[str, object]:
    """The registry ``shared`` fields for any Marian *group* export - a
    family/collection code (``itc``, ``gmq``, ``zle``) or an underscore-joined
    macro-language name (``cat_oci_spa``) that ``_marian_pair``'s plain
    ``xx-yy`` pair extraction cannot resolve to one dedicated direction.

    Real per-checkpoint coverage always comes from ``vocab.json``, never the
    repo name:

    - A ``>>xxx<<`` target-prefix token set (``opus-mt-itc-itc``,
      ``opus-mt-tc-big-en-cat_oci_spa``) makes it many-to-many: the token is
      mandatory, and ``TranslationModel`` applies it automatically from
      ``target_token_template``.
    - **No** tokens at all (``opus-mt-gmq-en``, ``opus-mt-tc-big-zle-en``,
      ``opus-mt-tc-big-cat_oci_spa-en``) is not a defect - it means nothing
      needs disambiguating: a many-source, one-fixed-target export. The
      fixed target is the repo name's own final segment, but that alone is
      never trusted (a prior sweep proved family-code-from-name wrong): it
      has to also be one of the card's own declared languages, with the
      remaining declared languages becoming the source set. A repo name
      whose final segment disagrees with the card is refused rather than
      guessed.
    """
    codes, native = _marian_group_languages(repo_id, files, model_id)
    if codes:
        entry: Dict[str, object] = {"target_token_template": ">>{code}<<"}
        source = _marian_group_source(name)
        if source is None:
            # Family -> the same family (`opus-mt-itc-itc`,
            # `opus-mt-tc-big-gmw-gmw`): the source side of the name is a
            # collection code, so every language the tokens select is also a
            # language the encoder reads. Any-to-any.
            entry["languages"] = codes
        else:
            # One language -> a family (`opus-mt-tc-big-en-zle`,
            # `opus-mt-en-gmq`, `opus-mt-tc-big-en-cat_oci_spa`). The
            # `>>xxx<<` tokens are the *target* set only; the encoder was
            # trained on `source` alone. Publishing the token set as a flat
            # `languages` list made the router offer `ru -> uk` on an
            # English-only encoder, which tokenises Cyrillic into `<unk>` and
            # answers the same punctuation for every target - the
            # same-output-for-different-targets signature.
            entry["src_languages"] = [source]
            entry["tgt_languages"] = codes
        if native:
            entry["native_codes"] = native
        return entry

    stem = name[:-len("-onnx")] if name.endswith("-onnx") else name
    tgt = stem.rsplit("-", 1)[-1]
    declared = {str(code) for code in (declared_langs or ())}
    srcs = sorted(declared - {tgt})
    if not srcs or tgt not in declared:
        raise SkipRepo(
            f"{name!r} is a group model with no >>xxx<< target token and "
            f"its final name segment {tgt!r} does not agree with the "
            f"card's declared languages {sorted(declared)}; refusing to "
            f"guess the fixed target")
    return {"src_languages": srcs, "tgt_languages": [tgt]}


def _marian_group_note(err: str, shared: Dict[str, object]) -> str:
    """The registry ``notes`` for a Marian group export.

    Three shapes, and they are not interchangeable - the note is what a
    caller reads to find out which direction the model actually runs:

    - ``languages``: family -> the same family, any-to-any.
    - ``src_languages`` + a ``>>xxx<<`` template: one language -> a family.
      The token set is the *target* side; the encoder reads one source.
    - ``src_languages`` and no template: many sources, one fixed target,
      nothing to disambiguate.

    The middle case used to fall through to the third and print the model
    backwards: ``opus-mt-en-gmq`` was described as "many sources, one fixed
    target ('da')" while the same run wrote ``src_languages: ["en"]`` beside
    it. Correcting that by hand in the committed JSON is what the old merge
    then reverted on every sync.
    """
    if "languages" in shared:
        return (f"opus-mt group model ({err}). Any-to-any across the "
                f"{len(shared['languages'])} languages its own vocabulary "
                f"carries a >>xxx<< target token for; the token is mandatory "
                f"and is applied automatically.")
    source = shared["src_languages"][0]
    if "target_token_template" in shared:
        return (f"opus-mt group model ({err}). {source} -> the "
                f"{len(shared['tgt_languages'])} languages its own vocabulary "
                f"carries a >>xxx<< target token for; the token is mandatory "
                f"and is applied automatically. The token set is the *target* "
                f"side only - the encoder was trained on {source} alone.")
    return (f"opus-mt group model ({err}). Many sources, one fixed target "
            f"({shared['tgt_languages'][0]!r}); its vocabulary carries no "
            f">>xxx<< token, so there is nothing to disambiguate.")


def _check_language_tokens(repo_id: str, tokenizer_json: str, spec: dict) -> None:
    """Each prompt tag is one added token of this export's tokenizer."""
    added = {token["content"] for token in
             json.loads(raw_file(repo_id, tokenizer_json)).get("added_tokens", ())}
    missing = sorted(code for code in spec["native_codes"].values()
                     if spec["language_token"].format(code=code) not in added)
    if missing:
        raise SkipRepo(
            f"{tokenizer_json} has no single token for the prompt tags of "
            f"{', '.join(missing)}; the model would read them as text")


def translate_entries(repo_id: str, detail: dict, readme: str) -> Dict[str, dict]:
    """Every precision variant of one translation repo."""
    name = repo_id.split("/")[1]
    model_id = MODEL_ID_OVERRIDES.get(
        name, name[:-len("-onnx")] if name.endswith("-onnx") else name)
    if model_id in WITHDRAWN:
        raise SkipRepo(WITHDRAWN[model_id])
    if model_id in _UNSUPPORTED_TOKENIZATION:
        raise SkipRepo(_UNSUPPORTED_TOKENIZATION[model_id])
    files = _files_of(detail)
    arch = _arch(detail, files, model_id)
    license_id = _license_of(detail, readme, model_id)
    fine_tune_base = FINE_TUNE_BASES.get(model_id)

    shared: Dict[str, object] = {"arch": arch}
    if arch in ARCH_EXTRAS:
        shared["extra"] = ARCH_EXTRAS[arch]
    if arch == "marian":
        # Before any coverage is read off this repo: check the export can
        # encode its own source language at all.
        _marian_source_coverage(repo_id, files)
    declared_langs = (detail.get("cardData") or {}).get("language") or []
    opus_named = re.fullmatch(r"opus-mt-[a-z]{2,3}-[a-z]{2,3}-onnx", name) is not None

    marian_multilingual = None
    if arch == "marian" and not opus_named and isinstance(declared_langs, list) \
            and len(declared_langs) > 2:
        # A multilingual Marian export (liv4ever-mt): any-to-any within its
        # set, target chosen by a <2xx> prefix token - not the single
        # dedicated pair `_marian_pair` expects. The `tc-big`/ROMANCE-style
        # group models also declare >2 languages but pick their target with a
        # `>>xxx<<` token instead, so this only fires when `<2xx>` tokens are
        # actually present; otherwise it falls through to `_marian_pair`,
        # which knows what to do with (or skip) a `>>xxx<<` group model.
        try:
            marian_multilingual = _marian_multilingual_languages(repo_id, files, model_id)
        except SkipRepo:
            marian_multilingual = None

    if model_id in BILINGUAL_FINETUNES:
        shared.update(BILINGUAL_FINETUNES[model_id])
    elif marian_multilingual is not None:
        codes, native_codes = marian_multilingual
        shared["languages"] = codes
        shared["target_token_template"] = "<2{code}>"
        if native_codes:
            shared["native_codes"] = native_codes
    elif arch == "marian" and (name.startswith("opus-mt-tc-big-cat_oci_spa-en")
                               or name.startswith("opus-mt-tc-big-en-cat_oci_spa")):
        # `_marian_pair`'s regex only matches a plain `opus-mt-XX-YY` name;
        # these two have a `tc-big-` infix and an underscore-joined
        # macro-language side (`cat_oci_spa` = Catalan+Occitan+Spanish), which
        # is not an ISO 639-5 *collection* code (`tag_scope("cat_oci_spa")` is
        # `None`) - so they never raise `GroupModel` either. Handled through
        # the same `_marian_group_entry` the `GroupModel` branch below uses -
        # it reads real coverage from `vocab.json` regardless of why the name
        # didn't parse as a plain pair.
        shared.update(_marian_group_entry(repo_id, name, files, declared_langs, model_id))
    elif arch == "marian":
        try:
            pair, base, token = _marian_pair(name, readme, detail)
        except GroupModel as err:
            # A family/collection-code model (`opus-mt-itc-itc`,
            # `opus-mt-gmq-en`, `opus-mt-tc-big-zle-en`): any-to-any inside
            # the family if its vocabulary carries `>>xxx<<` tokens
            # (target chosen by the mandatory prefix), or many-source/
            # one-fixed-target if it carries none at all (nothing to
            # disambiguate - see `_marian_group_entry`).
            shared.update(_marian_group_entry(repo_id, name, files, declared_langs, model_id))
            base_match = _BASE_MODEL_RE.search(readme)
            if base_match:
                shared["base_model"] = f"Helsinki-NLP/{base_match.group(1)}"
            shared["notes"] = _marian_group_note(str(err), shared)
        else:
            shared["pair"] = pair
            shared["base_model"] = base if "/" in base else f"Helsinki-NLP/{base}"
            # Only an OPUS-MT export takes its token from the vocabulary. A
            # fine-tune can keep its base's `>>xxx<<` tokens and still be
            # trained without one: afrigloss-opus-mt-en-yo matches its
            # reference output on 6 of 6 sentences without `>>yor<<` and on
            # 2 of 6 with it.
            if not token and opus_named:
                token = _pair_target_token(repo_id, files, pair[1])
            if token:
                shared["target_token"] = token
                if opus_named:
                    regional = _pair_regional_target_tokens(
                        repo_id, files, pair[1])
                    if regional:
                        shared["regional_target_tokens"] = regional
    elif arch == "madlad":
        shared.update(_madlad_coverage(model_id, *_madlad_languages(repo_id, files)))
    elif arch == "t5-prefix":
        # Coverage cannot be read off the artifacts here. The SentencePiece
        # model is a general subword vocabulary and carries no language
        # tokens to enumerate, so what this model translates is only stated on
        # its card - hand-transcribed into `T5_PREFIX_MODELS`, and refused
        # rather than guessed for a repo that is not in it.
        spec = T5_PREFIX_MODELS[model_id]
        shared["languages"] = list(spec["languages"])
        shared["prefix_templates"] = dict(spec["prefix_templates"])
        shared["notes"] = spec["notes"]
    elif arch == "indictrans2":
        directions = None
        for suffix, dirs in INDICTRANS2_DIRECTIONS.items():
            if name.startswith(suffix):
                directions = dirs
                break
        if directions is None:
            raise SkipRepo(
                f"{name!r} does not match a known IndicTrans2 direction "
                f"({', '.join(INDICTRANS2_DIRECTIONS)})")
        # INDICTRANS2_TAGS is hand-transcribed straight from the model card in
        # FLORES shape ("kas_Arab"); normalise it the same way every other
        # multilingual source is, so the registry does not carry a fourth
        # code system for exactly one arch.
        #
        # Normalising the *routing* spelling is not enough on its own. The
        # model's own vocabulary is written in the FLORES tags, and
        # `IndicProcessor.preprocess` puts the two tags on the input verbatim;
        # given `en` it raises rather than translating. So the FLORES spelling
        # has to survive the normalisation as `native_codes`, which is what
        # `TranslationModel.native_code` reads. Dropping it (as this branch
        # first did) makes every IndicTrans2 call raise
        # "'en' is not an IndicTrans2 language tag".
        from linguonnx.detect.labels import to_bcp47
        native: Dict[str, str] = {}
        def _norm_indic(tags):
            out = []
            for t in tags:
                try:
                    tag = to_bcp47(t)
                except Exception:
                    tag = t
                out.append(tag)
                native[tag] = t
            return sorted(set(out))
        shared["src_languages"], shared["tgt_languages"] = \
            _norm_indic(directions[0]), _norm_indic(directions[1])
        shared["native_codes"] = dict(sorted(native.items()))
    elif arch == "causal-lm":
        spec = CAUSAL_LM_MODELS[model_id]
        _assert_declared_covers(detail, model_id, spec["languages"])
        shared.update({key: value for key, value in spec.items()
                       if key != "language_token"})
    elif arch == "mbart":
        raise SkipRepo(
            "model_type=mbart with no verified pair in BILINGUAL_FINETUNES: "
            "an mBART fine-tune keeps the base's whole language-token "
            "inventory, so the artifacts do not say which directions the "
            "weights serve")
    elif model_id in MULTILINGUAL_LANGUAGE_OVERRIDES:
        shared.update(MULTILINGUAL_LANGUAGE_OVERRIDES[model_id])
    else:
        languages, native_codes = _multilingual_languages(repo_id, files)
        _assert_declared_covers(detail, model_id, languages)
        shared["languages"] = languages
        if native_codes:
            shared["native_codes"] = dict(sorted(native_codes.items()))
    if arch == "mbart":
        shared["native_codes"] = _mbart_native_codes(
            repo_id, files, shared["pair"])

    entries: Dict[str, dict] = {}
    for suffix, prefix in (("", ""), ("-int8", "int8/")):
        if arch == "causal-lm":
            found = [prefix + name for name in CAUSAL_LM_GRAPHS[prefix]
                     if prefix + name in files]
            if not found:
                if prefix:
                    continue
                raise SkipRepo("missing graph model.onnx")
            graphs = {"model": found[0]}
        else:
            if prefix and (prefix + GRAPHS["encoder"]) not in files:
                continue
            graphs = {}
            for key, filename in GRAPHS.items():
                path = _resolve(files, prefix, filename)
                if path is None:
                    raise SkipRepo(f"missing graph {filename}")
                graphs[key] = path

        side: Dict[str, str] = {}
        for key, filename in SIDE_FILES[arch].items():
            path = _resolve(files, prefix, filename)
            if path is not None:
                side[key] = path
        if arch == "opennmt-bpe":
            # Two generations of OpenNMT-py export from ProxectoNos, same
            # graph shape, different side-file naming:
            #   nos-coda_iacobus-*: `onmt_vocab.json` + `<src>_35k.code`
            #     (BPE merges named after the source language, not the pair).
            #   nos-mt-*: `nos_vocab.json` + a single unqualified `source.bpe`
            #     shared by fp32/int8 (never duplicated under `int8/`).
            if "vocab" not in side:
                vocab_path = _resolve(files, prefix, "nos_vocab.json")
                if vocab_path is not None:
                    side["vocab"] = vocab_path
            if "pair" in shared:
                bpe_path = _resolve(files, prefix, f"{shared['pair'][0]}_35k.code")
                if bpe_path is None:
                    bpe_path = _resolve(files, prefix, "source.bpe")
                if bpe_path is not None:
                    side["bpe_code"] = bpe_path
        if arch == "t5-prefix" and "tokenizer_json" not in side \
                and not {"spm", "added_tokens"} <= set(side):
            # Two tokenizer shapes, and neither half is optional. A
            # SentencePiece export needs its added tokens too - the cuneiform
            # signs are not pieces, and without them every sign in the input
            # encodes to <unk> silently. A tokenizer.json carries both.
            raise SkipRepo(
                f"an instruction-prefixed T5 needs either spiece.model *and* "
                f"added_tokens.json, or a tokenizer.json carrying both; this "
                f"export has {sorted(side)}")
        if arch == "nllb" and "tokenizer_config" in side:
            config = json.loads(raw_file(repo_id, side["tokenizer_config"]))
            if not config.get("clean_up_tokenization_spaces"):
                del side["tokenizer_config"]
        missing = [k for k in REQUIRED_SIDE_FILES[arch] if k not in side]
        if missing:
            raise SkipRepo(f"missing required side files: {', '.join(missing)}")
        if arch == "causal-lm":
            _check_language_tokens(repo_id, side["tokenizer_json"],
                                   CAUSAL_LM_MODELS[model_id])

        extra = _with_external_data(files, graphs.values())
        size = sum(files.get(p, 0)
                   for p in list(graphs.values()) + list(side.values()) + extra)

        entry = {
            "model_id": model_id + suffix,
            "hf_repo": repo_id,
            "arch": arch,
            "graphs": graphs,
            "side_files": side,
            "extra_files": extra,
        }
        entry.update({k: v for k, v in shared.items() if k != "arch"})
        entry["license"] = license_id
        entry["license_tier"] = LICENSE_TIERS[license_id]
        if fine_tune_base in NON_COMMERCIAL_BASES:
            entry["license_tier"] = "non-commercial"
            entry["license_note"] = NON_COMMERCIAL_BASES[fine_tune_base]
        entry["size_mb"] = max(1, round(size / 1e6))
        entry["precision"] = "int8" if prefix else "fp32"
        provenance_org, release_date = _provenance_for(entry["model_id"])
        if provenance_org:
            entry["provenance_org"] = provenance_org
        if release_date:
            entry["release_date"] = release_date
        if arch in UNRUNNABLE_ARCHS:
            entry["runnable"] = False
            entry["unrunnable_reason"] = UNRUNNABLE_ARCHS[arch]
        entries[entry["model_id"]] = entry
    return entries


# ---------------------------------------------------------------------------
# LID entries
# ---------------------------------------------------------------------------

def lid_entries(repo_id: str, detail: dict, readme: str) -> Dict[str, dict]:
    name = repo_id.split("/")[1]
    model_id = MODEL_ID_OVERRIDES.get(
        name, name[:-len("-onnx")] if name.endswith("-onnx") else name)
    files = _files_of(detail)
    license_id = _license_of(detail, readme, model_id)

    if "labels.json" not in files:
        # Reached only through `classify()`'s transformer branch: a
        # `model.onnx` + `config.json` + tokenizer export with no fastText
        # side files.
        return _transformer_lid_entries(repo_id, model_id, files, license_id)

    config = json.loads(raw_file(repo_id, "config.json"))
    labels = json.loads(raw_file(repo_id, "labels.json"))
    num_labels = len(labels) if isinstance(labels, (list, dict)) else None
    if not num_labels:
        raise SkipRepo("labels.json is empty")
    # lid.176 is hierarchical-softmax; everything else is a plain softmax head.
    loss = str(config.get("loss", "softmax")).lower()
    if loss not in ("softmax", "hs"):
        raise SkipRepo(f"unknown loss {loss!r}")

    side = {}
    for key, filename in (("vocab", "vocab.txt"), ("labels", "labels.json"),
                          ("config", "config.json")):
        if filename not in files:
            raise SkipRepo(f"missing {filename}")
        side[key] = filename
    # A hierarchical-softmax model (lid.176) cannot decode without its tree:
    # the ONNX graph emits scores over internal nodes, not labels. Required
    # exactly when loss == "hs", and refused when it is missing, because the
    # entry would download cleanly and then fail at the first prediction.
    if loss == "hs":
        if "hs_tree.json" not in files:
            raise SkipRepo("loss is 'hs' but the repo has no hs_tree.json")
        side["hs_tree"] = "hs_tree.json"
    elif "hs_tree.json" in files:
        raise SkipRepo("repo ships hs_tree.json but declares a softmax loss")

    entries = {}
    for suffix, candidates in (
            ("", [f for f in files if f.endswith(".onnx")
                  and ".int8." not in f]),
            ("-int8", [f for f in files if f.endswith(".onnx")
                       and ".int8." in f])):
        if not candidates:
            continue
        onnx_file = sorted(candidates)[0]
        extra = _with_external_data(files, [onnx_file])
        entries[model_id + suffix] = {
            "model_id": model_id + suffix,
            "hf_repo": repo_id,
            "onnx_file": onnx_file,
            "side_files": dict(side),
            "license": license_id,
            "engine": "fasttext-onnx",
            "loss": loss,
            "num_labels": num_labels,
            "size_mb": max(1, round(
                (files.get(onnx_file, 0)
                 + sum(files.get(f, 0) for f in list(side.values()) + extra))
                / 1e6)),
            "precision": "int8" if suffix else "fp32",
        }
        if extra:
            entries[model_id + suffix]["extra_files"] = extra
    return entries


#: Caveats for LID entries, found by running the model on real text. Keyed
#: by model id; emitted as the default ``notes`` of every precision variant.
LID_NOTES: Dict[str, str] = {
    "afrolid_1.5": (
        "AfroLID v1.5 (UBC-NLP), an XLM-R classifier over 517 African "
        "languages; its ISO 639-3 labels are reported as BCP-47 tags. "
        "Upstream behaviour, reproduced with the unmodified PyTorch "
        "checkpoint: short Yoruba sentences can come out as Wolof or Fula "
        "with a top-1 probability under 0.4 (1 of 8 FLORES-200 devtest "
        "Yoruba sentences, 'O ko ago ilekun WiFi, O wi.'). Longer Yoruba is "
        "classified yor with or without tone marks. Text in a language "
        "outside the 517 still gets an African label, at times with a "
        "probability over 0.9 (English, French, Portuguese and Chinese "
        "FLORES-200 sentences); the model's nan_lang label did not fire "
        "for any of them."),
}


def _transformer_lid_entries(repo_id: str, model_id: str,
                             files: Dict[str, int],
                             license_id: str) -> Dict[str, dict]:
    """Entries for a transformer sequence-classification LID export.

    `linguonnx.detect` runs it with the ``transformer-onnx`` engine: the
    export's own ``tokenizer.json`` and ``config.json`` ``id2label`` are all
    it reads. Every label must be a language code, because the detector
    reports labels as BCP-47 tags; a dialect, emotion or topic classifier
    shares this file shape and is refused here.
    """
    from linguonnx.detect.labels import is_registered_subtag, to_bcp47

    config = json.loads(raw_file(repo_id, "config.json"))
    arches = config.get("architectures") or [config.get("model_type", "?")]
    if not any(a.endswith("ForSequenceClassification") for a in arches):
        raise SkipRepo(
            f"not a sequence classifier (architectures={arches}): "
            f"linguonnx.detect runs fastText-hash LID models and "
            f"transformer *ForSequenceClassification heads only")
    problem_type = config.get("problem_type") or "single_label_classification"
    if problem_type != "single_label_classification":
        raise SkipRepo(f"problem_type {problem_type!r} is not a softmax head")
    if "tokenizer.json" not in files:
        raise SkipRepo("transformer classifier without a tokenizer.json")
    labels = list((config.get("id2label") or {}).values())
    if not labels:
        raise SkipRepo("config.json has no id2label")
    def _is_language(label: str) -> bool:
        try:
            return is_registered_subtag(to_bcp47(label))
        except ValueError:
            return False

    not_languages = [l for l in labels if not _is_language(l)]
    if not_languages:
        raise SkipRepo(
            f"{len(not_languages)} of {len(labels)} labels are not language "
            f"codes (e.g. {not_languages[:3]}); the detector reports BCP-47 "
            f"tags")

    side = {"tokenizer_json": "tokenizer.json", "config": "config.json"}
    entries = {}
    for suffix, candidates in (
            ("", [f for f in files if f.endswith(".onnx")
                  and ".int8." not in f]),
            ("-int8", [f for f in files if f.endswith(".onnx")
                       and ".int8." in f])):
        if not candidates:
            continue
        onnx_file = sorted(candidates)[0]
        extra = _with_external_data(files, [onnx_file])
        entry = {
            "model_id": model_id + suffix,
            "hf_repo": repo_id,
            "onnx_file": onnx_file,
            "side_files": dict(side),
            "license": license_id,
            "engine": "transformer-onnx",
            "num_labels": len(labels),
            "size_mb": max(1, round(
                (files.get(onnx_file, 0)
                 + sum(files.get(f, 0) for f in list(side.values()) + extra))
                / 1e6)),
            "precision": "int8" if suffix else "fp32",
        }
        if extra:
            entry["extra_files"] = extra
        if model_id in LID_NOTES:
            entry["notes"] = LID_NOTES[model_id]
        entries[model_id + suffix] = entry
    return entries


# ---------------------------------------------------------------------------
# Merge + write
# ---------------------------------------------------------------------------

_MISSING = object()


def merge_preserving(existing: Dict[str, dict],
                     generated: Dict[str, dict],
                     ) -> Tuple[Dict[str, dict],
                                Dict[str, Dict[str, object]]]:
    """Merge a fresh crawl into the committed registry without losing curation.

    The rule is positive: this script owns :data:`GENERATED_KEYS` and nothing
    else. A generated key is written (or dropped, if the generator stopped
    emitting it); every other key in the committed entry is carried across
    untouched, whether or not anyone remembered to name it. Keys in
    :data:`HUMAN_OWNED_KEYS` win even against a competing generated value -
    that is the ``notes`` case, where the generator writes a default sentence
    and the committed text may carry a measured caveat.

    Returns ``(merged, overruled)``. ``overruled`` maps ``model_id -> {key:
    the value the generator wanted}`` for every field where the committed
    value won. It is committed to ``model_index/overruled.json``, which is
    what keeps a curated field from freezing the entry: the merged registry
    text no longer changes when an upstream card is rewritten, but that file
    does, so the rewrite still lands in front of a reviewer as drift.
    """
    merged: Dict[str, dict] = {}
    overruled: Dict[str, Dict[str, object]] = {}
    for model_id, entry in generated.items():
        previous = existing.get(model_id, {})
        combined = {k: v for k, v in entry.items() if k in GENERATED_KEYS}
        for key, value in previous.items():
            if key not in GENERATED_KEYS or key in HUMAN_OWNED_KEYS:
                if key in entry and entry[key] != value:
                    overruled.setdefault(model_id, {})[key] = entry[key]
                combined[key] = value
        merged[model_id] = combined
    return merged, overruled


def human_owned_losses(existing: Dict[str, dict],
                       merged: Dict[str, dict]) -> List[Tuple[str, str]]:
    """``(model_id, key)`` pairs whose curated value this run would destroy.

    **This is a tripwire on :func:`merge_preserving`, not a runtime guard.**
    As long as that function is correct this cannot fire, and it never has:
    the merge copies every key in exactly the set checked here verbatim, so
    the two agree by construction. Stating that plainly matters, because a
    check that cannot fail is easy to mistake for a check that is passing.

    It is kept because the thing it watches is the thing that broke. The old
    merge lost 22 curated notes and ``--check`` reported ordinary drift,
    since it compared the merged text against the committed file - by which
    point the loss had already been folded into both sides. This compares the
    merge *inputs* instead, so the next edit to that function that reaches
    past :data:`GENERATED_KEYS` stops the sync by name rather than shipping.
    """
    losses = []
    for model_id, previous in existing.items():
        after = merged.get(model_id)
        if after is None:  # entry withdrawn from the Hub; reported as stale
            continue
        for key, value in previous.items():
            if key in GENERATED_KEYS and key not in HUMAN_OWNED_KEYS:
                continue
            if after.get(key, _MISSING) != value:
                losses.append((model_id, key))
    return losses



#: The entry keys that list language codes. ``directions`` and the keys of
#: ``prefix_templates`` are transcribed in BCP-47 and are only checked.
_CODE_LIST_KEYS = ("pair", "languages", "src_languages", "tgt_languages")


#: Model spellings that mean something else as a language tag, or nothing.
#: They apply here only: a caller's ``arn_Latn`` is Mapudungun.
MODEL_CODE_ALIASES: Dict[str, str] = {
    # M2M100 calls Northern Sotho ``ns``, a code ISO never assigned.
    "ns": "nso",
    # Projecte Aina added a token for Aranese to NLLB and called it
    # ``arn_Latn``, which ISO assigns to Mapudungun.
    "arn_Latn": "oc",
}


def complete_native_codes(model_id: str, entry: dict) -> dict:
    """Write every code as BCP-47 and give ``native_codes`` one row per code.

    The extractors read codes in the model's own spelling (``spa_Latn``,
    ``ns``, ``sh``) and record only the overrides. This step moves each code
    to ``normalize_tag`` form and puts the model's spelling in
    ``native_codes``, so the runtime reads one table and never guesses. A
    curated override wins over the extracted spelling.

    Raises ``ValueError`` when two codes of one entry normalise to the same
    tag with different spellings, when ``native_codes`` names a tag the entry
    does not route, and when ``directions`` or a prefix key is not BCP-47.
    """
    from linguonnx.translate.graph import normalize_tag

    overrides = dict(entry.get("native_codes") or {})
    table: Dict[str, str] = {}
    out = dict(entry)
    for key in _CODE_LIST_KEYS:
        if key not in entry:
            continue
        tags: List[str] = []
        for code in entry[key]:
            tag = normalize_tag(MODEL_CODE_ALIASES.get(code, code))
            native = overrides.get(tag, code)
            if table.setdefault(tag, native) != native:
                raise ValueError(
                    f"{model_id}: {tag!r} is spelled both {table[tag]!r} and "
                    f"{native!r}; native_codes must name the one token")
            if tag not in tags:
                tags.append(tag)
        out[key] = tags
    transcribed = [code for pair in entry.get("directions") or ()
                   for code in pair]
    transcribed += [code for key in entry.get("prefix_templates") or {}
                    for code in key.split(">", 1)]
    for code in transcribed:
        if normalize_tag(code) != code:
            raise ValueError(f"{model_id}: transcribed code {code!r} is not "
                             f"BCP-47; write {normalize_tag(code)!r}")
        table.setdefault(code, overrides.get(code, code))
    # A regional label (`pt-BR` for `>>pob<<`) has a row without a node when
    # its language is routed: it only spells the target token.
    from linguonnx.detect.labels import REGIONAL_LABELS
    regional = {tag: overrides[tag] for tag in REGIONAL_LABELS.values()
                if tag in overrides and tag.split("-")[0] in table}
    table.update(regional)
    stale = sorted(set(overrides) - set(table))
    if stale:
        raise ValueError(f"{model_id}: native_codes names {stale}, which the "
                         f"entry does not route")
    out["native_codes"] = dict(sorted(table.items()))
    return out


def _sorted_json(registry: Dict[str, dict]) -> str:
    """Stable text: entries sorted by id, keys sorted inside each entry.

    Re-running on an unchanged Hub must produce a byte-identical file, or
    ``--check`` is worthless and every sync makes a noisy diff.
    """
    ordered = {model_id: dict(sorted(registry[model_id].items()))
               for model_id in sorted(registry)}
    return json.dumps(ordered, indent=2, ensure_ascii=False,
                      sort_keys=False) + "\n"


#: Where `test_registry_invariants.py` reads the one fact not derivable from
#: the committed registry JSON: what each repo's own Hub card declares.
#: Written by this script (see `build`/`main`) so it never goes stale by
#: hand-editing - a repo missing from it would make the card-bound-coverage
#: tests skip exactly the entry they exist to catch.
CARD_LANGUAGES_PATH = REPO_ROOT / "test" / "data" / "hub_card_languages.json"

#: Cached listing of repo id -> pinned commit sha, written by this script. It
#: lets ``--check --offline`` verify the registry without the Hub.
REVISIONS_PATH = REPO_ROOT / "test" / "data" / "hub_revisions.json"

_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _hub_revisions(registries: Iterable[Dict[str, dict]]) -> Dict[str, str]:
    return {entry["hf_repo"]: entry["revision"]
            for registry in registries for entry in registry.values()
            if "hf_repo" in entry and "revision" in entry}


def check_offline() -> int:
    """Verify the committed registry against the cached revision listing."""
    registries = [json.loads((INDEX_DIR / f"{kind}.json").read_text(
        encoding="utf-8")) for kind in ("translate", "lid")]
    hub = [(model_id, entry) for registry in registries
           for model_id, entry in registry.items() if "hf_repo" in entry]
    bad = [model_id for model_id, entry in hub
           if not _SHA_RE.fullmatch(entry.get("revision", ""))]
    for model_id in bad:
        print(f"  ! {model_id}: no 40-hex revision", file=sys.stderr)
    cached = json.loads(REVISIONS_PATH.read_text(encoding="utf-8")) \
        if REVISIONS_PATH.exists() else {}
    stale = cached != _hub_revisions(registries)
    if stale:
        print("hub_revisions.json: DRIFT - the cached listing differs from "
              "the registry", file=sys.stderr)
    print(f"hub entries: {len(hub)}, with revision: {len(hub) - len(bad)}")
    return 1 if bad or stale else 0


def build() -> Tuple[Dict[str, dict], Dict[str, dict], List[Tuple[str, str]],
                     Dict[str, List[str]]]:
    translate: Dict[str, dict] = {}
    lid: Dict[str, dict] = {}
    skipped: List[Tuple[str, str]] = []
    card_languages: Dict[str, List[str]] = {}

    repos = list_repos()
    for index, summary in enumerate(sorted(repos, key=lambda r: r["id"]), 1):
        repo_id = summary["id"]
        print(f"[{index}/{len(repos)}] {repo_id}", file=sys.stderr)
        try:
            detail = repo_detail(repo_id)
        except Exception as err:
            skipped.append((repo_id, f"detail fetch failed: {err}"))
            continue
        # Every repo gets a key, even when its card declares no language list
        # at all (MADLAD's does not) - `None` there is itself the fact the
        # invariant tests need: "the card says nothing", not "not looked up
        # yet". Only a real list becomes a list of codes.
        card = detail.get("cardData") or {}
        declared = card.get("language")
        # The Hub refuses anything but a bare ISO code in `language`, so a
        # card that distinguishes scripts has to put the full tags in
        # `language_bcp47` - `akk` in one, `akk-Latn` in the other. Reading
        # only the first would make the card look like it claims less than it
        # does, and the subset test would then reject a correct entry.
        bcp47 = card.get("language_bcp47")
        codes = [str(code) for code in declared] if isinstance(declared, list) else []
        if isinstance(bcp47, list):
            codes += [str(code) for code in bcp47 if str(code) not in codes]
        card_languages[repo_id] = codes or None
        files = _files_of(detail)
        kind = classify(files, detail.get("config"))
        if kind is None:
            continue
        try:
            readme = raw_file(repo_id, "README.md") if "README.md" in files else ""
            if kind == "translate":
                entries = translate_entries(repo_id, detail, readme)
                translate.update(entries)
            else:
                entries = lid_entries(repo_id, detail, readme)
                lid.update(entries)
            for entry in entries.values():
                entry["revision"] = detail["sha"]
        except SkipRepo as err:
            skipped.append((repo_id, str(err)))
        except Exception as err:
            skipped.append((repo_id, f"{type(err).__name__}: {err}"))
    return translate, lid, skipped, card_languages


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 if the committed registry "
                             "differs from what the Hub now says")
    parser.add_argument("--offline", action="store_true",
                        help="with --check: verify revisions against the "
                             "cached listing, without the Hub")
    args = parser.parse_args(argv)
    if args.offline:
        if not args.check:
            parser.error("--offline needs --check")
        return check_offline()
    if args.check:
        for kind in ("translate", "lid"):
            _PINS.update(_hub_revisions([json.loads(
                (INDEX_DIR / f"{kind}.json").read_text(encoding="utf-8"))]))

    translate, lid, skipped, card_languages = build()
    if not translate or not lid:
        print("refusing to write an empty registry; is the Hub reachable?",
              file=sys.stderr)
        return 2
    # After the empty-registry guard, so these entries cannot hide a crawl
    # that reached nothing.
    translate.update({model_id: dict(entry)
                      for model_id, entry in RULE_BASED_MODELS.items()})
    translate = {model_id: complete_native_codes(model_id, entry)
                 for model_id, entry in translate.items()}

    drift = False
    # A skipped repo used to exist only as a line on stderr, so a model that
    # dropped out of the registry left no trace anywhere a reviewer looks:
    # `--check` diffs the committed JSON against a freshly generated one, and
    # a repo that fails extraction on every run is missing from both sides of
    # that diff every time. Committing the skip list turns "this model quietly
    # stopped being published" into a reviewable diff.
    skipped_path = INDEX_DIR / "skipped.json"
    skipped_text = json.dumps(dict(sorted(skipped)), indent=2,
                              ensure_ascii=False) + "\n"
    skipped_current = skipped_path.read_text(encoding="utf-8") \
        if skipped_path.exists() else ""
    if skipped_current != skipped_text:
        drift = True
        if args.check:
            print("skipped.json: DRIFT - the set of unregisterable repos "
                  "changed", file=sys.stderr)
        else:
            skipped_path.write_text(skipped_text, encoding="utf-8")
            print(f"skipped.json: wrote {len(skipped)} entries")

    # test_registry_invariants.py's card-bound-coverage tests need this cache
    # to include every repo the registry currently cites, or they silently
    # skip exactly the entry they exist to catch (see CARD_LANGUAGES_PATH).
    # Only the repos that the registry cites: other org repos (phoonnx
    # voices, audio models) have no place in a translation test cache.
    cited = {entry["hf_repo"] for registry in (translate, lid)
             for entry in registry.values() if "hf_repo" in entry}
    card_languages = {repo: langs for repo, langs in card_languages.items()
                      if repo in cited}
    card_text = json.dumps(dict(sorted(card_languages.items())), indent=2,
                           ensure_ascii=False) + "\n"
    card_current = CARD_LANGUAGES_PATH.read_text(encoding="utf-8") \
        if CARD_LANGUAGES_PATH.exists() else ""
    if card_current != card_text:
        drift = True
        if args.check:
            print("hub_card_languages.json: DRIFT - the cached card "
                  "languages changed", file=sys.stderr)
        else:
            CARD_LANGUAGES_PATH.write_text(card_text, encoding="utf-8")
            print(f"hub_card_languages.json: wrote {len(card_languages)} entries")

    revisions_text = json.dumps(
        dict(sorted(_hub_revisions((translate, lid)).items())), indent=2) + "\n"
    revisions_current = REVISIONS_PATH.read_text(encoding="utf-8") \
        if REVISIONS_PATH.exists() else ""
    if revisions_current != revisions_text:
        drift = True
        if args.check:
            print("hub_revisions.json: DRIFT - the cached listing changed",
                  file=sys.stderr)
        else:
            REVISIONS_PATH.write_text(revisions_text, encoding="utf-8")
            print(f"hub_revisions.json: wrote "
                  f"{len(_hub_revisions((translate, lid)))} entries")

    for kind, generated in (("translate", translate), ("lid", lid)):
        path = INDEX_DIR / f"{kind}.json"
        existing = json.loads(path.read_text(encoding="utf-8")) \
            if path.exists() else {}
        _assert_generated_keys_declared(generated)
        merged, overruled = merge_preserving(existing, generated)

        # An upstream card really can carry newer truth than the committed
        # note. Keeping the curated text is the right default - a measured
        # caveat cannot be re-derived, a description can be rewritten by hand
        # in a minute - but keeping it *silently* would freeze the entry:
        # because the merged text then equals the committed file, the
        # `text == current` comparison below sees nothing, and a card
        # rewritten to "deprecated, do not use" would leave `--check`
        # reporting "in sync". 111 entries carry a committed `notes` and only
        # 22 of those are measured caveats.
        #
        # So what the generator *wanted* is committed too. The registry keeps
        # the human's text; `overruled.json` keeps the machine's, and an
        # upstream rewrite changes that file and fails `--check` like any
        # other drift. Unlike failing on the disagreement itself - which can
        # never be cleared, since a curated note differs from the generated
        # one by definition - this gate is cleared the normal way: review the
        # diff, fold in anything real, commit.
        overruled_path = INDEX_DIR / f"{kind}_overruled.json"
        overruled_text = _sorted_json(overruled) if overruled else "{}\n"
        overruled_current = overruled_path.read_text(encoding="utf-8") \
            if overruled_path.exists() else ""
        if overruled_current != overruled_text:
            drift = True
            if args.check:
                print(f"OVERRULED-DRIFT {kind}.json: the generator now wants "
                      f"a different value for a field a human owns; the "
                      f"committed text is kept, review "
                      f"{overruled_path.name} for what changed",
                      file=sys.stderr)
            else:
                overruled_path.write_text(overruled_text, encoding="utf-8")
                print(f"{kind}_overruled.json: wrote {len(overruled)} entries")
        for model_id, fields in sorted(overruled.items()):
            for key in sorted(fields):
                print(f"OVERRULED {kind}.json {model_id}: kept the committed "
                      f"{key!r} over the generator's", file=sys.stderr)

        # The class `--check` was blind to: it compared the merged text with
        # the committed file, so a clobbered `notes` read as ordinary drift.
        losses = human_owned_losses(existing, merged)
        if losses:
            print(f"{kind}.json: this run would DESTROY curated data:",
                  file=sys.stderr)
            for model_id, key in losses:
                print(f"  ! {model_id}: {key}", file=sys.stderr)
            print("  refusing to write; fix merge_preserving / "
                  "GENERATED_KEYS first", file=sys.stderr)
            return 1

        # DATA-007 inverted rather than closed: a key that is in neither list
        # - a typo (`note` for `notes`), or a field whose generator was
        # deleted - is now preserved forever and is invisible to every check
        # above, because `_assert_generated_keys_declared` only ever sees the
        # *generated* registry. Listing them is enough; failing on them would
        # contradict the whole point, which is that an undeclared curated
        # field survives without asking permission first.
        undeclared = sorted({
            (model_id, key) for model_id, entry in merged.items()
            for key in entry
            if key not in GENERATED_KEYS and key not in HUMAN_OWNED_KEYS})
        for model_id, key in undeclared:
            print(f"CURATED {kind}.json {model_id}: {key!r} is in neither "
                  f"GENERATED_KEYS nor HUMAN_OWNED_KEYS; preserved as "
                  f"hand-authored", file=sys.stderr)

        text = _sorted_json(merged)
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if text == current:
            print(f"{kind}.json: up to date ({len(generated)} entries)")
            continue
        drift = True
        added = sorted(set(generated) - set(existing))
        removed = sorted(set(existing) - set(generated))
        if args.check:
            print(f"{kind}.json: DRIFT - {len(added)} new, {len(removed)} "
                  f"stale, content differs", file=sys.stderr)
            for model_id in added:
                print(f"  + {model_id}", file=sys.stderr)
            for model_id in removed:
                print(f"  - {model_id}", file=sys.stderr)
        else:
            path.write_text(text, encoding="utf-8")
            print(f"{kind}.json: wrote {len(generated)} entries "
                  f"(+{len(added)} new, -{len(removed)} stale)")

    for repo_id, reason in skipped:
        print(f"skipped {repo_id}: {reason}", file=sys.stderr)

    # A silently-skipped repo is drift too: `--check` diffs the committed
    # JSON against a freshly generated one, and a repo that fails extraction
    # on *every* run is missing from both sides of that diff every time - the
    # comparison alone can never catch it (this is exactly how 43 published
    # models went unnoticed: skip, not drift). So any skip outside the
    # documented, hand-reviewed allowlist fails `--check` on its own,
    # independent of whether the JSON text changed.
    def _stem(repo_id: str) -> str:
        name = repo_id.split("/")[-1]
        return name[:-len("-onnx")] if name.endswith("-onnx") else name

    _allowlisted = (set(_KNOWN_UNRESOLVED_GROUP_MODELS) | set(_KNOWN_ARCH_MISMATCH)
                    | set(_UNSUPPORTED_TOKENIZATION) | set(UNREDISTRIBUTABLE)
                    | set(WITHDRAWN))
    unexpected_skips = [
        (repo_id, reason) for repo_id, reason in skipped
        if _stem(repo_id) not in _allowlisted
    ]
    if args.check and unexpected_skips:
        print(f"{len(unexpected_skips)} translate/lid repo(s) on the Hub "
              f"cannot be registered and are not in the documented "
              f"allowlist:", file=sys.stderr)
        for repo_id, reason in unexpected_skips:
            print(f"  ! {repo_id}: {reason}", file=sys.stderr)
        return 1

    if args.check and drift:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
