"""Classify a Hub repo and parse its card and files into entries."""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from registry import hub
from registry.hub import HOST, USER_AGENT
from registry.labels import (_PREFIX_TARGET_TOKEN_RE, _REGION_ONLY_TOKEN_RE,
                             _assert_declared_covers, _madlad_coverage,
                             _madlad_languages, _mbart_native_codes,
                             _multilingual_languages, _without_default_script)
from registry.tables import (ARCH_EXTRAS, BILINGUAL_FINETUNES,
                             CAUSAL_LM_GRAPHS, CAUSAL_LM_MODELS,
                             FINE_TUNE_BASES, GRAPHS, GroupModel,
                             LICENSE_DISPLAY, LICENSE_TIERS,
                             MARIAN_MULTILINGUAL_OVERRIDES, MODEL_ID_OVERRIDES,
                             MULTILINGUAL_LANGUAGE_OVERRIDES,
                             NON_COMMERCIAL_BASES, REQUIRED_SIDE_FILES,
                             SIDE_FILES, SkipRepo, UNREDISTRIBUTABLE,
                             UNRUNNABLE_ARCHS, WITHDRAWN,
                             _UNSUPPORTED_TOKENIZATION, _provenance_for)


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
    vocab = json.loads(hub.raw_file(repo_id, "vocab.json"))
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
    vocab = json.loads(hub.raw_file(repo_id, "vocab.json"))
    return {tag: f">>{body}<<" for body, tag in REGIONAL_LABELS.items()
            if tag.split("-")[0] == tgt and f">>{body}<<" in vocab}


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
    vocab = json.loads(hub.raw_file(repo_id, "vocab.json"))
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
    vocab = json.loads(hub.raw_file(repo_id, "vocab.json"))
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
        vocab = set(json.loads(hub.raw_file(repo_id, "vocab.json")))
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
             json.loads(hub.raw_file(repo_id, tokenizer_json)).get("added_tokens", ())}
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
            config = json.loads(hub.raw_file(repo_id, side["tokenizer_config"]))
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

    config = json.loads(hub.raw_file(repo_id, "config.json"))
    labels = json.loads(hub.raw_file(repo_id, "labels.json"))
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

    config = json.loads(hub.raw_file(repo_id, "config.json"))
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
