"""Curated tables, paths and the key contract of the registry."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, FrozenSet, Optional, Tuple


HF_API = "/api/models"
HF_RAW = "/{repo}/raw/{rev}/{path}"
AUTHOR = "OpenVoiceOS-Model-Exports"

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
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
    #: https://huggingface.co/OpenVoiceOS-Model-Exports/m2m100_418M_bam_fr_rel_news_ft-onnx :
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
    #: `OpenVoiceOS-Model-Exports/m2m100_418M_<pair>-onnx` Hub card's "Selecting the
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
        "then": [
            {"callable": "desacordo_ortografico:convert",
             "callable_args": {"source": "ao1990-br", "target": "ao1990-pt"}},
            {"callable": "desacordo_ortografico:convert_grammar",
             "callable_args": {"source": "pt-BR", "target": "pt-PT"}},
        ],
        "extra": "rules",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "size_mb": 0,
        "notes": ("Converter from Brazilian to European Portuguese "
                  "(TigreGotico/desacordo_ortografico). It runs after a "
                  "model that writes mixed or Brazilian Portuguese. It "
                  "changes the words that its cited pair table holds, then "
                  "the spelling (contato to contacto), then the grammar "
                  "(haver + participle to ter). It has no reverse "
                  "direction here."),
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
    "callable", "callable_args", "then", "extra", "source_variety",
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

#: tests skip exactly the entry they exist to catch.
CARD_LANGUAGES_PATH = REPO_ROOT / "test" / "data" / "hub_card_languages.json"

#: Cached listing of repo id -> pinned commit sha, written by this script. It
#: lets ``--check --offline`` verify the registry without the Hub.
REVISIONS_PATH = REPO_ROOT / "test" / "data" / "hub_revisions.json"
