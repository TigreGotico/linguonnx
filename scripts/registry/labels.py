"""Language codes of a model: card, vocab and native tag maps."""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from registry import hub
from registry.hub import HOST, USER_AGENT
from registry.tables import MADLAD_FINETUNES, SkipRepo


#: `<2xx>` / `>>xx<<` target-selector tokens, shared by MADLAD (T5, SentencePiece
#: pieces) and a multilingual Marian export like liv4ever-mt (plain vocab.json
#: keys). Both spell it `<2code>`; opus-mt group models spell it `>>code<<`
#: instead (see `_TARGET_TOKEN_RE`). The suffix may be a numeric UN M.49
#: region, as in `<2es_419>`.
_PREFIX_TARGET_TOKEN_RE = re.compile(r"^<2([A-Za-z]{2,3}(?:_[A-Za-z0-9]+)?)>$")
#: MADLAD's vocabulary also carries a handful of bare ISO-3166 REGION tokens
#: (`<2CA>`, `<2IR>`, `<2NL>`, `<2RU>`, `<2ZW>`). They match the target-token
#: shape but name a country, not a language, so claiming them as coverage
#: would advertise translation into "Zimbabwe". Language subtags are
#: lowercase by convention; an all-uppercase 2-letter code is a region.
_REGION_ONLY_TOKEN_RE = re.compile(r"^[A-Z]{2}$")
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
    data = json.loads(hub.raw_file(repo_id, "special_tokens_map.json"))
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
    data = json.loads(hub.raw_file(repo_id, "special_tokens_map.json"))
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
