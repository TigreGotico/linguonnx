"""Language tag resolution, and region fallbacks for a caller tag that no
model names as written.

Each fallback function takes ``addressable``, the set of tags some runnable
model names, and returns tags or endpoint pairs to try in its place.
"""

import logging
import re
from typing import AbstractSet, Dict, List, Optional, Tuple

from linguatag import (LanguageTagError, lang_distance, likely_script,
                       parse_tag, standardize_lang, with_default_region)

#: The graph's logger, so that log filters on the graph module still match.
LOG = logging.getLogger("linguonnx.translate.graph")


class MalformedTagError(ValueError):
    """A caller passed something that is not a language tag at all.

    Not a :class:`~linguonnx.translate.graph.NoRouteError`: ``"kea"`` has no model, ``"!!!"`` is junk.
    """


#: Private-use nodes, keyed by lowercase spelling, kept in canonical spelling.
#: Without them the region fallback in :meth:`TranslationGraph._node` maps the
#: Barranquenho key to ``ext`` (Extremaduran). ``ext-PT-x-barrancos`` is nine
#: letters, over the BCP-47 limit of eight, and is accepted for the same node.
NONSTANDARD_TAGS: Dict[str, str] = {
    "ext-pt-x-barranco": "ext-PT-x-barranco",
    "ext-pt-x-barrancos": "ext-PT-x-barranco",
}


#: Macrolanguage -> the member that models name it by. `no` is served by the
#: models of `nb` (Bokmal), the default member; `nn` stays a separate node.
MACRO_DEFAULT_MEMBER: Dict[str, str] = {"no": "nb"}


def normalize_tag(tag: str, strict: bool = False) -> str:
    """Normalise any language tag shape to the graph's BCP-47 node name.

    ``por_Latn``, ``POR`` and ``pt`` give one node.

    ``strict=False`` is the registry path: unparseable input is lowercased with
    a warning, so one exotic model code cannot break graph construction.
    ``strict=True`` is the caller path: it raises :class:`MalformedTagError`,
    because a lowercased pseudo-node would surface as "unsupported language".
    """
    from linguonnx.detect.labels import to_bcp47

    tag = tag.strip()
    if not tag:
        raise MalformedTagError("empty language tag")
    if tag.lower() in NONSTANDARD_TAGS:
        return NONSTANDARD_TAGS[tag.lower()]
    # Only `to_bcp47` drops a redundant script, so turn the hyphenated script
    # suffix ("ace-Arab") into FLORES' underscore. A region ("fr-CA") stays.
    if "-" in tag:
        base, _, suffix = tag.rpartition("-")
        if base and len(suffix) == 4 and suffix[0].isupper() and suffix[1:].islower():
            tag = f"{base}_{suffix}"
    try:
        if "_" in tag:
            return to_bcp47(tag)
        if len(tag) <= 3 and tag.isalpha():
            return to_bcp47(tag)
        parse_tag(tag)
        return standardize_lang(tag)
    except (LanguageTagError, ValueError) as err:
        if strict:
            raise MalformedTagError(
                f"{tag!r} is not a usable language tag: {err}") from err
        LOG.warning("%r is not a parseable language tag; using %r as a graph "
                    "node as-is", tag, tag.lower())
        return tag.lower()


def _exact(tag: str) -> str:
    """The standard form of a caller tag, or the tag itself for a node that
    only the registry names."""
    try:
        return normalize_tag(tag, strict=True)
    except MalformedTagError:
        return tag


def _is_bare(tag: str) -> bool:
    """True when *tag* has no region, script or variant: `es`, `por_Latn`."""
    try:
        return "-" not in normalize_tag(tag, strict=True)
    except MalformedTagError:
        return "-" not in tag.strip()


#: A language subtag followed by a region alone: `es-ES`, `es-419`.
REGION_TAG_RE = re.compile(r"^([a-z]{2,3})-(?:[A-Z]{2}|[0-9]{3})$")


def same_script(tag: str, other: str) -> bool:
    """Whether two tags write in one script. An unknown script matches any."""
    script, other_script = likely_script(tag), likely_script(other)
    return script is None or other_script is None or script == other_script


def closer_region_node(node: str, addressable: AbstractSet[str]) -> Optional[str]:
    """The region node CLDR matching rates closer to ``node`` than the bare
    language, or ``None``: `es-MX` gives `es-419`, `es-GQ` keeps `es`."""
    match = REGION_TAG_RE.match(node)
    if not match:
        return None
    base = match.group(1)
    best, best_distance = None, lang_distance(node, base)
    for candidate in addressable:
        found = REGION_TAG_RE.match(candidate)
        if found and found.group(1) == base:
            distance = lang_distance(node, candidate)
            if distance < best_distance:
                best, best_distance = candidate, distance
    return best


def _other_pairs(src: str, tgt: str, new_src: str, new_tgt: str
                 ) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for pair in ((new_src, tgt), (src, new_tgt), (new_src, new_tgt)):
        if pair != (src, tgt) and pair[0] != pair[1] and pair not in out:
            out.append(pair)
    return out


def regional_fallbacks(src: str, tgt: str, addressable: AbstractSet[str]
                       ) -> List[Tuple[str, str]]:
    """Endpoint pairs to try when ``src -> tgt`` has no route.

    Drops a region the models do not distinguish, the source's first, then
    the target's, then both. Keeps a region whose default script differs
    from its language's (`az-RU`), and any script, variant or private-use
    subtag (`sr-Latn`, `ext-PT-x-barranco`).
    """
    def base(node: str) -> str:
        match = REGION_TAG_RE.match(node)
        if match and match.group(1) in addressable \
                and same_script(node, match.group(1)):
            return match.group(1)
        return node

    return _other_pairs(src, tgt, base(src), base(tgt))


def default_region_fallbacks(src: str, tgt: str, addressable: AbstractSet[str],
                             bare_src: bool = True, bare_tgt: bool = True
                             ) -> List[Tuple[str, str]]:
    """Endpoint pairs to try after :func:`regional_fallbacks` found nothing.

    A bare language is tried at its default region (`es` as `es-ES`) when
    that node exists and keeps the language and its script (`yue-CN` is
    Simplified, so `yue` never takes it). An endpoint sent with a region
    keeps its node.
    """
    def regional(node: str, bare: bool) -> str:
        if not bare:
            return node
        default = with_default_region(node)
        match = REGION_TAG_RE.match(default)
        if match and match.group(1) == node and default in addressable \
                and likely_script(default) == likely_script(node):
            return default
        return node

    return _other_pairs(src, tgt, regional(src, bare_src), regional(tgt, bare_tgt))


def hint_pairs(src: str, tgt: str) -> List[Tuple[str, str]]:
    """The pair and its forms without a region subtag, for the failure hints.

    A filtered-out model is not in the graph, so :func:`regional_fallbacks`
    cannot see its language; `kab-DZ` must still find the `kab` model.
    """
    def base(tag: str) -> str:
        match = REGION_TAG_RE.match(tag)
        if match and same_script(tag, match.group(1)):
            return match.group(1)
        return tag
    return list(dict.fromkeys([(src, tgt), (base(src), tgt),
                               (src, base(tgt)), (base(src), base(tgt))]))
