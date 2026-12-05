"""Region fallbacks for a caller tag that no model names as written.

Each function takes ``addressable``, the set of tags some runnable model
names, and returns tags or endpoint pairs to try in its place.
"""

import re
from typing import AbstractSet, List, Optional, Tuple

from linguatag import lang_distance, likely_script, with_default_region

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
