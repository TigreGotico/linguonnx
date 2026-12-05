"""Routing: which model, or chain of models, translates src -> tgt.

Nodes are BCP-47 tags. An edge is a :class:`Capability`: one model's claim
that it translates some set of directions. A bilingual model is one directed
edge. A multilingual model is a covering set, stored once and expanded when a
pair is resolved. :meth:`TranslationGraph.route` returns a :class:`Route`, an
ordered list of :class:`Hop`. Nothing here loads a model.

Capabilities that this library cannot run (see :func:`entry_runnability`) never
route. ``max_model_mb`` bounds the download size of one model on a route, and
every structure the search reads comes from :func:`_build_index`, so the
budget applies everywhere or nowhere. With ``oversize_fallback`` a pair that
nothing under the cap serves is retried with the cap raised to each oversized
model size in turn, smallest first, up to ``LINGUONNX_MAX_DOWNLOAD_MB``.

A candidate route sorts by ``_route_key``, lowest first. ``prefer`` orders only
the first elements: ``fewest_hops`` is (flagged hops, hops, unproven,
multilingual hops), ``dedicated`` is (flagged hops, multilingual hops, hops).
Both end with (non-specialist hops, recency, licence tier, pivot rank, total
size, model ids). A pivot is a configured preference or an endpoint of a
dedicated edge, ordered by ``pivot_ranking``. Each leg keeps its best
dedicated and best multilingual candidate. ``docs/routing.md`` has the full
behaviour.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import itertools
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import date
from functools import lru_cache
from typing import (Dict, FrozenSet, Iterable, List, Optional, Sequence,
                    Tuple, Union)

from linguatag import (LanguageTagError, lang_distance, language_scope,
                       likely_script, parent, parse_tag, standardize_lang,
                       with_default_region)

from linguonnx.limits import DEFAULT_MAX_MODEL_MB, MAX_MODEL_MB
from linguonnx.translate import distance as _distance

LOG = logging.getLogger(__name__)

__all__ = [
    "NoRouteError",
    "MalformedTagError",
    "InvalidRouteError",
    "Capability",
    "Hop",
    "Route",
    "TranslationGraph",
    "DEFAULT_PIVOT_PREFERENCE",
    "REGIONAL_PIVOTS",
    "PIVOT_RANKINGS",
    "LICENSE_TIERS",
    "SPECIALIST_MAP",
    "UNSET",
    "normalize_tag",
    "entry_runnability",
    "is_specialist_for",
]


class NoRouteError(LookupError):
    """No chain of models within ``max_hops`` connects the two languages."""


class MalformedTagError(ValueError):
    """A caller passed something that is not a language tag at all.

    Not a :class:`NoRouteError`: ``"kea"`` has no model, ``"!!!"`` is junk.
    """


class InvalidRouteError(ValueError):
    """A caller-supplied :class:`Route` is not executable as written."""


# Licence tiers, low number = fewer strings attached. A route is only as
# permissive as its most restrictive hop, so the route tier is the max.
LICENSE_TIERS: Dict[str, int] = {
    "permissive": 0,
    "share-alike": 1,
    "non-commercial": 2,
}

#: Ordered pivot preference. Spanish comes first because it keeps more of the
#: Iberian morphology and lexicon than English does. Any endpoint of a dedicated
#: edge is a pivot too, later in the order.
DEFAULT_PIVOT_PREFERENCE: Tuple[str, ...] = ("es", "en", "fr", "de", "ru", "zh", "ar")

#: Languages that prefer a non-English pivot. A pivot absent from the graph is
#: skipped.
REGIONAL_PIVOTS: Dict[str, Tuple[str, ...]] = {
    # Iberian romance + Basque: Spanish keeps more than English does.
    "pt": ("es",), "gl": ("es",), "ca": ("es",), "ast": ("es",),
    "eu": ("es",), "an": ("es",), "oc": ("es", "fr"),
    # Continental romance
    "it": ("es", "fr"), "ro": ("it", "fr"), "co": ("it",), "sc": ("it",),
    # Germanic
    "nl": ("de",), "af": ("nl",), "da": ("sv", "de"), "sv": ("da", "de"),
    "nb": ("sv", "da"), "no": ("sv", "da"), "nn": ("no", "sv"),
    # Slavic
    "uk": ("ru",), "be": ("ru",), "bg": ("ru",), "sr": ("hr", "ru"),
    "hr": ("sr",), "bs": ("hr", "sr"), "sk": ("cs",), "cs": ("sk",),
}


#: Languages that no model names, with the graph languages of the same small
#: group. The no-route message names them; nothing routes to them. `raj` is
#: the ISO 639-2 code of Rajasthani, and Glottolog puts Marwari in its
#: Rajasthani clade (raja1256). The linguatag tree is too uneven to derive
#: these rows: many of its clades are whole families.
RELATED_LANGUAGES: Dict[str, Tuple[str, ...]] = {"mwr": ("raj",)}

#: Accepted values for ``pivot_ranking``. ``"auto"`` is phonological when
#: orthography2ipa is installed, else table.
PIVOT_RANKINGS: Tuple[str, ...] = ("auto", "phonological", "table")


#: Private-use nodes, keyed by lowercase spelling, kept in canonical spelling.
#: Without them the region fallback in :meth:`TranslationGraph._node` maps the
#: Barranquenho key to ``ext`` (Extremaduran). ``ext-PT-x-barrancos`` is nine
#: letters, over the BCP-47 limit of eight, and is accepted for the same node.
NONSTANDARD_TAGS: Dict[str, str] = {
    "ext-pt-x-barranco": "ext-PT-x-barranco",
    "ext-pt-x-barrancos": "ext-PT-x-barranco",
}


#: Institution that owns a language, for the specialist tie-break. Keyed on
#: graph nodes (after :func:`normalize_tag`), script suffixes included. It only
#: breaks ties; an explicit ``route=`` or ``models=`` wins.
#:
#: ``ast`` goes to Proxecto Nós and ``an`` to Projecte AINA, by proximity: Asturian
#: sits on the Galician continuum, Aragonese borders Catalonia.
SPECIALIST_MAP: Dict[str, str] = {
    # Basque
    "eu": "HiTZ",
    # Galician-Portuguese continuum: Asturian by proximity, see above.
    "gl": "Proxecto Nós",
    "ast": "Proxecto Nós",
    # Catalan + its transitional neighbours: Aragonese and Occitan/Aranese by
    # proximity, see above. Occitan and Aranese are the same graph node.
    "ca": "Projecte AINA",
    "an": "Projecte AINA",
    "oc": "Projecte AINA",
    # Indic block (AI4Bharat / IndicTrans2). Base tags as `normalize_tag`
    # resolves the registry's FLORES-style codes to, including the
    # script-qualified nodes the registry keeps distinct.
    "as": "AI4Bharat", "bn": "AI4Bharat", "brx": "AI4Bharat",
    "doi": "AI4Bharat", "gom": "AI4Bharat", "gu": "AI4Bharat",
    "hi": "AI4Bharat", "kn": "AI4Bharat", "ks": "AI4Bharat",
    "ks-Deva": "AI4Bharat", "mai": "AI4Bharat", "ml": "AI4Bharat",
    "mni": "AI4Bharat", "mni-Mtei": "AI4Bharat", "mr": "AI4Bharat",
    "ne": "AI4Bharat", "or": "AI4Bharat", "pa": "AI4Bharat",
    "sa": "AI4Bharat", "sat": "AI4Bharat", "sd": "AI4Bharat",
    "sd-Deva": "AI4Bharat", "ta": "AI4Bharat", "te": "AI4Bharat",
    "ur": "AI4Bharat",
    # West-African pairs Masakhane trained and published themselves.
    "bm": "Masakhane", "bbj": "Masakhane", "fon": "Masakhane",
    "ee": "Masakhane", "mos": "Masakhane",
    # Finno-Ugric/smugri minority languages TartuNLP maintains, distinct from
    # Livonian: liv4ever is the dedicated specialist for `liv` specifically
    # (below), even though TartuNLP's own smugri model also covers it.
    "et": "TartuNLP", "vro": "TartuNLP", "sma": "TartuNLP",
    # Livonian: liv4ever is a smaller, more specific project than TartuNLP's
    # general smugri model, and wins for `liv` even though both cover it.
    "liv": "liv4ever",
}

#: Specialists whose multilingual model measures better than the dedicated
#: bilingual one, so under ``fewest_hops`` it outranks it. IndicTrans2 wins all
#: 16 measured Indic pairs (``docs/routing.md``). TartuNLP's smugri model loses
#: en>et 43.0 vs 49.5 and et>en 47.3 vs 56.0, so it is not listed.
OUTRANKS_DEDICATED = frozenset({"AI4Bharat"})


def is_specialist_for(provenance_org: Optional[str], src: str, tgt: str) -> bool:
    """Whether an org is *the* named specialist for either side of a pair."""
    if not provenance_org:
        return False
    return SPECIALIST_MAP.get(src) == provenance_org \
        or SPECIALIST_MAP.get(tgt) == provenance_org


def _recency_sort_value(release_date: Optional[str]) -> float:
    """Sort value, lower first (more recent). Unknown is infinitely old.

    ``release_date`` is the upstream publish date, not the mirror timestamp.
    """
    if not release_date:
        return float("inf")
    try:
        year, month, day = (int(part) for part in release_date.split("-"))
        return -date(year, month, day).toordinal()
    except (TypeError, ValueError):
        LOG.warning("unparseable release_date %r; treating as unknown",
                    release_date)
        return float("inf")


def _same_script(tag: str, other: str) -> bool:
    """Whether two tags write in one script. An unknown script matches any."""
    script, other_script = likely_script(tag), likely_script(other)
    return script is None or other_script is None or script == other_script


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


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def missing_extra_packages(extra: str) -> List[str]:
    """The packages that ``linguonnx[extra]`` requires and that are not installed.

    Empty when linguonnx has no installed metadata.
    """
    try:
        requirements = importlib.metadata.requires("linguonnx") or []
    except importlib.metadata.PackageNotFoundError:
        return []
    wanted = _normalize_name(extra)
    missing = []
    for requirement in requirements:
        marker = re.search(r"""extra\s*==\s*['"]([^'"]+)['"]""", requirement)
        if marker is None or _normalize_name(marker.group(1)) != wanted:
            continue
        name = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0)
        if _normalize_name(name) == "linguonnx":
            continue
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    return missing


def entry_runnability(entry: Dict) -> Tuple[bool, Optional[str]]:
    """``(runnable, reason)`` for one ``translate.json`` entry.

    A model runs unless its entry says otherwise. A ``callable`` entry needs
    its module importable, and an ``extra`` entry needs the extra's packages.
    A multi-target Marian model with no target token is refused, because it
    answers in whichever language it likes.
    """
    if entry.get("runnable") is False:
        return False, entry.get("unrunnable_reason") or "the registry marks it unrunnable"
    if entry.get("callable"):
        module = entry["callable"].partition(":")[0]
        try:
            missing = importlib.util.find_spec(module) is None
        except ModuleNotFoundError:
            missing = True
        if missing:
            return False, (f"the {module!r} package is not installed; "
                           f"install linguonnx[{entry['extra']}]")
    if entry.get("extra"):
        missing = missing_extra_packages(entry["extra"])
        if missing:
            return False, (f"{', '.join(missing)} not installed; install "
                           f"linguonnx[{entry['extra']}]")
    # A many-source, one-target group export (`opus-mt-tc-big-cat_oci_spa-en`)
    # has no target to select, so it needs no token. Absent target lists count
    # as ambiguous.
    targets = entry.get("tgt_languages") if entry.get("tgt_languages") is not None \
        else entry.get("languages")
    single_target = isinstance(targets, list) and len(targets) == 1
    multi_target = entry["arch"] == "marian" and not entry.get("pair") \
        and not single_target
    if multi_target and not (entry.get("target_token")
                             or entry.get("target_token_template")):
        LOG.warning(
            "%s is a multi-target Marian model with no target_token and no "
            "target_token_template; it cannot select a target language and "
            "would translate into an arbitrary one. Excluded from routing.",
            entry["model_id"])
        return False, ("multi-target Marian model with no target token; it "
                       "cannot select which language it translates into")
    return True, None


@lru_cache(maxsize=None)
def _registry_runnability(model_id: str) -> Tuple[bool, Optional[str]]:
    """Runnability of a model with no stated flag. Only a registry entry can say no."""
    from linguonnx.model_manager import list_models

    entry = list_models(kind="translate").get(model_id)
    if entry is None:
        return True, None
    return entry_runnability(entry)


@dataclass(frozen=True)
class Capability:
    """What one model claims it can translate.

    A capability also says whether this library can run it.

    ``pair`` set: a bilingual model, one directed edge.
    ``pair`` None, both ``src_languages`` and ``tgt_languages`` None: a
    multilingual model, any-to-any across ``languages``.
    ``pair`` None, one of them set: a directional model (IndicTrans2
    ``en-indic``) that translates only from the source set into the target set;
    the other side falls back to ``languages``.
    ``directions`` set: the exact edges, for a model that is neither a clique
    nor a source/target split (Thalesian Akkadian has 5 of the 6 edges over
    ``{akk, akk-Latn, en}``). It wins over the other shapes.

    ``runnable=None`` means not stated: the registry entry decides.
    """

    model_id: str
    arch: str
    license: str
    license_tier: str
    size_mb: int
    languages: FrozenSet[str] = frozenset()
    pair: Optional[Tuple[str, str]] = None
    src_languages: Optional[FrozenSet[str]] = None
    tgt_languages: Optional[FrozenSet[str]] = None
    #: Exact ``(src, tgt)`` edges. Takes precedence over every other shape.
    directions: Optional[FrozenSet[Tuple[str, str]]] = None
    #: ``None`` means ask the registry.
    runnable: Optional[bool] = None
    #: Why it cannot run, for the final error.
    unrunnable_reason: Optional[str] = None
    #: Institution that trained this model ("HiTZ", "AI4Bharat", ...), or
    #: ``None``. Read only against :data:`SPECIALIST_MAP`.
    provenance_org: Optional[str] = None
    #: Upstream publish date ``"YYYY-MM-DD"``, or ``None`` when unverified.
    release_date: Optional[str] = None
    #: ``"int8"``/``"fp32"``, for the quality-flag gap check.
    precision: Optional[str] = None
    #: Measured chrF data in the registry's ``quality`` shape. Introspection only.
    quality: Optional[Dict] = None
    #: True when the registry's quality data flags this model. A flagged model
    #: serves a pair only when nothing else does.
    flagged: bool = False
    #: ``lang -> reason`` for languages this model must not read or write.
    barred_targets: Dict[str, str] = field(default_factory=dict)
    barred_sources: Dict[str, str] = field(default_factory=dict)
    #: Regional targets the model writes through its own token (`pt-BR`).
    regional_targets: FrozenSet[str] = frozenset()

    @property
    def is_specialist(self) -> bool:
        """Whether :attr:`provenance_org` names a specialist for some language."""
        return bool(self.provenance_org) and \
            self.provenance_org in SPECIALIST_MAP.values()

    @property
    def is_cached(self) -> bool:
        """Whether every file this model needs is on disk.

        Goes through the module, so a test can replace ``model_manager.is_cached``.
        """
        from linguonnx import model_manager

        return model_manager.is_cached(self.model_id, kind="translate")

    def within_size_cap(self, max_model_mb: Optional[int],
                        count_cached_as_free: bool = True) -> bool:
        """Whether the size budget admits this model.

        The budget is on the download, so a cached model passes when
        ``count_cached_as_free`` is true.
        """
        if max_model_mb is None or self.size_mb <= max_model_mb:
            return True
        return count_cached_as_free and self.is_cached

    @property
    def is_runnable(self) -> bool:
        """Whether :meth:`TranslationModel.translate` can execute this."""
        if self.runnable is not None:
            return self.runnable
        return _registry_runnability(self.model_id)[0]

    @property
    def unrunnable_because(self) -> Optional[str]:
        """Why :attr:`is_runnable` is false, else ``None``."""
        if self.is_runnable:
            return None
        if self.runnable is False:
            return self.unrunnable_reason or "no reason recorded"
        return _registry_runnability(self.model_id)[1] or "no reason recorded"

    @property
    def dedicated(self) -> bool:
        """True when the model is the pair rather than covering it."""
        return self.pair is not None

    @property
    def directional(self) -> bool:
        """True for a covering-set model that cannot run backwards."""
        return self.pair is None and (
            self.src_languages is not None or self.tgt_languages is not None)

    @property
    def tier_rank(self) -> int:
        return LICENSE_TIERS.get(self.license_tier, max(LICENSE_TIERS.values()))

    def covers(self, src: str, tgt: str) -> bool:
        # `src == tgt` is refused for every shape: a bilingual `itc -> itc`
        # entry is a group model, and would answer in an arbitrary member.
        if src == tgt or tgt in self.barred_targets \
                or src in self.barred_sources:
            return False
        if self.directions is not None:
            return (src, tgt) in self.directions
        if self.pair is not None:
            return self.pair == (src, tgt)
        if self.directional:
            return src in self._sources and tgt in self._targets
        return src in self.languages and tgt in self.languages

    def endpoints(self) -> FrozenSet[str]:
        barred = self.barred_targets.keys() & self.barred_sources.keys()
        if self.directions is not None:
            # Both sides of every edge, so `available_languages` agrees with `route`.
            return frozenset(lang for edge in self.directions
                             for lang in edge) - barred
        if self.pair is not None:
            return frozenset(self.pair) - barred
        if self.directional:
            # Falls back to `languages` like :meth:`covers`.
            return (self._sources | self._targets) - barred
        return self.languages - barred

    @property
    def _sources(self) -> FrozenSet[str]:
        return self.src_languages if self.src_languages is not None else self.languages

    @property
    def _targets(self) -> FrozenSet[str]:
        return self.tgt_languages if self.tgt_languages is not None else self.languages


@dataclass(frozen=True)
class Hop:
    """One model doing one directed language pair."""

    model_id: str
    src: str
    tgt: str
    arch: str
    license: str
    license_tier: str
    size_mb: int
    dedicated: bool
    #: True when the model is the named specialist for ``src`` or ``tgt``.
    specialist: bool = False
    #: The model's provenance org, which may not be the specialist for this pair.
    provenance_org: Optional[str] = None
    #: Upstream release date behind the recency tie-break.
    release_date: Optional[str] = None
    #: True when the registry's quality data flags this model.
    flagged: bool = False

    def __str__(self) -> str:
        kind = "dedicated" if self.dedicated else "multilingual"
        tags = [kind, self.license]
        if self.specialist:
            tags.append(f"specialist:{self.provenance_org}")
        if self.flagged:
            tags.append("flagged")
        return f"{self.src}->{self.tgt} via {self.model_id} ({', '.join(tags)})"


@dataclass(frozen=True)
class Route:
    """An ordered chain of hops from ``src`` to ``tgt``, plus the policy that chose it.

    ``len(route.hops) > 1`` says a pivot happened and ``route.pivots`` names it.
    """

    src: str
    tgt: str
    hops: Tuple[Hop, ...]
    prefer: str = "fewest_hops"
    max_hops: int = 2
    #: Position of each pivot in the candidate list. Empty for a direct route.
    pivot_rank: Tuple[int, ...] = ()
    #: The ranking behind ``pivot_rank``, ``"phonological"`` or ``"table"``.
    pivot_basis: str = "table"
    #: The ``max_model_mb`` this route was allowed past, or ``None`` when it
    #: fits the budget. Set only by the ``oversize_fallback`` search.
    waived_size_cap: Optional[int] = None
    #: The standard form of the target the caller asked for, when ``tgt``
    #: drops a region or script of it (`es-CO` served as `es`), else ``None``.
    requested_tgt: Optional[str] = None
    #: The model that would keep the dropped region and the option that
    #: admits it, or ``""`` when no such model exists.
    regional_hint: str = ""

    @property
    def used_oversize_fallback(self) -> bool:
        """Whether this route only exists because the size cap was waived."""
        return self.waived_size_cap is not None

    @property
    def n_hops(self) -> int:
        return len(self.hops)

    @property
    def pivots(self) -> Tuple[str, ...]:
        return tuple(hop.tgt for hop in self.hops[:-1])

    @property
    def model_ids(self) -> Tuple[str, ...]:
        return tuple(hop.model_id for hop in self.hops)

    @property
    def licenses(self) -> Tuple[str, ...]:
        return tuple(hop.license for hop in self.hops)

    @property
    def license_tier(self) -> str:
        """The most restrictive tier on the route - a chain is only as free as its worst hop."""
        worst = max(self.hops, key=lambda h: LICENSE_TIERS.get(h.license_tier, 99))
        return worst.license_tier

    @property
    def total_size_mb(self) -> int:
        return sum(hop.size_mb for hop in self.hops)

    @property
    def models_size_mb(self) -> int:
        """Disk cost of the distinct models on the route.

        :attr:`total_size_mb` sums per hop, as the ranking cost does.
        """
        return sum(size for _, size, _ in self._models())

    @property
    def cached_size_mb(self) -> int:
        """How much of :attr:`models_size_mb` is on disk now. Fetches nothing."""
        return sum(size for _, size, cached in self._models() if cached)

    @property
    def download_size_mb(self) -> int:
        """MB that running this route has to fetch."""
        return sum(size for _, size, cached in self._models() if not cached)

    def _models(self) -> Tuple[Tuple[str, int, bool], ...]:
        """``(model_id, size_mb, cached)`` once per distinct model, in order."""
        from linguonnx import model_manager

        seen, out = set(), []
        for hop in self.hops:
            if hop.model_id in seen:
                continue
            seen.add(hop.model_id)
            out.append((hop.model_id, hop.size_mb,
                        model_manager.is_cached(hop.model_id, kind="translate")))
        return tuple(out)

    @property
    def n_multilingual_hops(self) -> int:
        return sum(0 if hop.dedicated else 1 for hop in self.hops)

    @property
    def n_flagged_hops(self) -> int:
        """How many hops run a quality-flagged model."""
        return sum(1 for hop in self.hops if hop.flagged)

    @property
    def n_non_specialist_hops(self) -> int:
        """How many hops the pair's named specialist did not serve."""
        return sum(0 if hop.specialist else 1 for hop in self.hops)

    @property
    def specialist_hops(self) -> Tuple[Hop, ...]:
        """The hops a specialist served."""
        return tuple(hop for hop in self.hops if hop.specialist)

    def __str__(self) -> str:
        chain = " | ".join(str(h) for h in self.hops)
        waived = ""
        if self.waived_size_cap is not None:
            waived = (f", {self.waived_size_cap} MB size cap waived: "
                      f"nothing under it covers this pair")
        if self.requested_tgt is not None:
            waived += f", requested {self.requested_tgt}"
        return (f"[{self.src}->{self.tgt}, {self.n_hops} hop(s), "
                f"prefer={self.prefer}{waived}] {chain}")


def _has_clean_route(routes: Sequence[Route]) -> bool:
    """Whether any of ``routes`` runs on unflagged models alone."""
    return any(not route.n_flagged_hops for route in routes)


def _route_key(route: Route, prefer: str) -> tuple:
    """Score a route. Lower sorts first. The policy reorders the tuple only.

    Flagged hops come first under every policy. ``recency`` and ``tier`` take
    the worst hop.
    """
    hops = route.n_hops
    multi = route.n_multilingual_hops
    non_specialist = route.n_non_specialist_hops
    recency = max((_recency_sort_value(h.release_date) for h in route.hops),
                 default=float("inf"))
    tier = max(LICENSE_TIERS.get(h.license_tier, 99) for h in route.hops)
    size = route.total_size_mb
    tail = (non_specialist, recency, tier, route.pivot_rank, size,
            route.model_ids)
    if prefer == "dedicated":
        return (route.n_flagged_hops, multi, hops) + tail
    if prefer == "fewest_hops":
        unproven = sum(0 if hop.specialist and hop.provenance_org in OUTRANKS_DEDICATED else 1
                       for hop in route.hops)
        return (route.n_flagged_hops, hops, unproven, multi) + tail
    raise ValueError(
        f"unknown routing policy {prefer!r}; use 'fewest_hops' or 'dedicated'")


class _Unset:
    """Type of :data:`UNSET`."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNSET"


#: "The caller said nothing", where ``None`` already means *no cap*.
UNSET = _Unset()


@dataclass(frozen=True)
class _Index:
    """The searchable form of one capability set.

    A size cap yields a different index, so no part of the search can forget it.
    """

    bilingual: Dict[Tuple[str, str], List[Capability]]
    multilingual: Tuple[Capability, ...]
    dedicated_endpoints: Tuple[str, ...]
    languages: FrozenSet[str]
    #: Left out by the size cap, kept so the error can name them.
    oversized: Tuple[Capability, ...]
    #: The budget this index was built under, quoted in errors.
    max_model_mb: Optional[int]
    count_cached_as_free: bool


def _build_index(capabilities: Iterable[Capability],
                 max_model_mb: Optional[int],
                 count_cached_as_free: bool,
                 download_ceiling: Optional[int] = None) -> _Index:
    """Split the registry into what a search may use and what it may not.

    ``download_ceiling`` is a second per-model filter: over it and not on disk
    means out, however wide the escalation step.
    """
    bilingual: Dict[Tuple[str, str], List[Capability]] = {}
    multilingual: List[Capability] = []
    endpoints: set = set()
    kept: List[Capability] = []
    oversized: List[Capability] = []
    for cap in capabilities:
        if not cap.within_size_cap(max_model_mb, count_cached_as_free):
            oversized.append(cap)
            continue
        if download_ceiling is not None and cap.size_mb > download_ceiling \
                and not cap.is_cached:
            oversized.append(cap)
            continue
        kept.append(cap)
        if cap.dedicated:
            bilingual.setdefault(cap.pair, []).append(cap)
            endpoints.update(cap.pair)
        else:
            multilingual.append(cap)
    languages = frozenset().union(*(c.endpoints() for c in kept)) if kept \
        else frozenset()
    return _Index(bilingual=bilingual, multilingual=tuple(multilingual),
                  dedicated_endpoints=tuple(sorted(endpoints)),
                  languages=languages, oversized=tuple(oversized),
                  max_model_mb=max_model_mb,
                  count_cached_as_free=count_cached_as_free)


class TranslationGraph:
    """Resolve ``src -> tgt`` into a :class:`Route` over the registered models."""

    def __init__(
        self,
        capabilities: Iterable[Capability],
        pivot_preference: Sequence[str] = DEFAULT_PIVOT_PREFERENCE,
        prefer: str = "fewest_hops",
        max_hops: int = 2,
        max_routes: int = 10,
        pivot_ranking: str = "auto",
        max_model_mb: Union[int, None, "_Unset"] = UNSET,
        count_cached_as_free: Union[bool, "_Unset"] = UNSET,
        oversize_fallback: Union[bool, "_Unset"] = UNSET,
    ):
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        _route_key(  # fail on a bad policy name now, not on the first route()
            Route("a", "b", (Hop("x", "a", "b", "marian", "MIT", "permissive", 1, True),)),
            prefer,
        )
        self.capabilities: Tuple[Capability, ...] = tuple(capabilities)
        self.pivot_preference = tuple(normalize_tag(p) for p in pivot_preference)
        self.prefer = prefer
        self.max_hops = max_hops
        self.max_routes = max_routes
        if pivot_ranking not in PIVOT_RANKINGS:
            raise ValueError(
                f"unknown pivot_ranking {pivot_ranking!r}; "
                f"use one of {', '.join(PIVOT_RANKINGS)}")
        if pivot_ranking == "auto":
            pivot_ranking = "phonological" if _distance.available() else "table"
        elif pivot_ranking == "phonological" and not _distance.available():
            raise ValueError(
                "pivot_ranking='phonological' needs orthography2ipa; "
                "install linguonnx[distance], or use pivot_ranking='auto'")
        #: The ranking in force, never ``"auto"``.
        self.pivot_ranking = pivot_ranking

        # An unrunnable capability stays for error messages only, so
        # `can_translate` answers for what `translate` will do.
        runnable = [cap for cap in self.capabilities if cap.is_runnable]
        #: Rule-based converters between two varieties of one language
        #: (`pt-PT` -> `pt-BR`). They serve only that exact request, so they
        #: stay out of the search index.
        self._variety_converters: Dict[Tuple[str, str], Capability] = {
            cap.pair: cap for cap in runnable
            if cap.arch == "rules" and "-" in cap.pair[0]}
        self._runnable: Tuple[Capability, ...] = tuple(
            cap for cap in runnable if cap.pair not in self._variety_converters)
        #: Registered but not executable; named in :class:`NoRouteError`.
        self.unrunnable_capabilities: Tuple[Capability, ...] = tuple(
            cap for cap in self.capabilities if not cap.is_runnable)
        #: ``(capability, hint)`` pairs a licence filter dropped, and capabilities
        #: that only a fetch would make routable. The Translator fills both.
        self.excluded_capabilities: Sequence[Tuple[Capability, str]] = ()
        self.uncached_capabilities: Sequence[Capability] = ()

        self._by_model: Dict[str, Capability] = {
            cap.model_id: cap for cap in self.capabilities}
        self.max_model_mb = self._check_max_model_mb(max_model_mb)
        #: Whether a pair no model under the cap covers may use an oversized one.
        self._fallback_follows_cap = isinstance(oversize_fallback, _Unset)
        self.oversize_fallback = (isinstance(max_model_mb, _Unset)
                                  and MAX_MODEL_MB is None) \
            if self._fallback_follows_cap else bool(oversize_fallback)
        # With a fallback the cap bounds load latency, and on a warm cache the
        # cached-is-free exemption would waive it for every model.
        self.count_cached_as_free = (not self.oversize_fallback) \
            if isinstance(count_cached_as_free, _Unset) \
            else bool(count_cached_as_free)
        self._indexes: Dict[Tuple[Optional[int], bool], _Index] = {}
        self._index = self._index_for(self.max_model_mb,
                                      self.count_cached_as_free)
        # Every tag a runnable model names, whatever the cap, so `pt-BR`
        # resolves to `pt` even when `pt` is not currently routable.
        self._addressable = self._index_for(None, True).languages

    @staticmethod
    def _check_max_model_mb(value: Union[int, None, "_Unset"]) -> Optional[int]:
        """Resolve the size cap. ``UNSET`` reads the environment.

        The default is ``DEFAULT_MAX_MODEL_MB``, or the download budget when
        that is lower, so routing agrees with ``ensure_model_files``. An
        explicit ``None`` means no cap.
        """
        if isinstance(value, _Unset):
            value = MAX_MODEL_MB
            if value is None:
                from linguonnx.model_manager import download_budget_mb

                budget = download_budget_mb()
                value = DEFAULT_MAX_MODEL_MB if budget is None \
                    else min(budget, DEFAULT_MAX_MODEL_MB)
        if value is None:
            return None
        value = int(value)
        if value < 1:
            raise ValueError("max_model_mb must be at least 1, or None for no cap")
        return value

    def _index_for(self, max_model_mb: Optional[int],
                   count_cached_as_free: bool,
                   download_ceiling: Optional[int] = None) -> _Index:
        key = (max_model_mb, count_cached_as_free, download_ceiling)
        index = self._indexes.get(key)
        if index is None:
            index = _build_index(self._runnable, max_model_mb,
                                 count_cached_as_free, download_ceiling)
            self._indexes[key] = index
        return index

    def _resolve(self, max_model_mb: Union[int, None, "_Unset"],
                 count_cached_as_free: Optional[bool]) -> _Index:
        """The index a call runs against, after per-call overrides."""
        cap = self.max_model_mb if isinstance(max_model_mb, _Unset) \
            else self._check_max_model_mb(max_model_mb)
        free = self.count_cached_as_free if count_cached_as_free is None \
            else count_cached_as_free
        return self._index_for(cap, free)

    # -- oversize fallback ------------------------------------------------

    @staticmethod
    def _fallback_ceiling() -> Optional[int]:
        """The highest cap the fallback escalates to: the download budget."""
        from linguonnx.model_manager import download_budget_mb

        return download_budget_mb()

    def _fallback_steps(self, index: _Index, src: Optional[str] = None,
                        tgt: Optional[str] = None,
                        max_hops: Optional[int] = None) -> List[int]:
        """Ascending caps to retry under, one per oversized model size.

        Only models touching ``src`` or ``tgt`` count, exact up to two hops.
        Omit the pair for the whole graph. A cached model is exempt from the
        ceiling, which a step cannot carry, so :func:`_build_index` re-applies
        it per model.
        """
        cap = index.max_model_mb
        if cap is None:
            return []
        ceiling = self._fallback_ceiling()
        hops = self.max_hops if max_hops is None else max_hops
        endpoint_filter = (src is not None or tgt is not None) and hops <= 2
        sizes = set()
        for capability in index.oversized:
            # Oversized by construction.
            if endpoint_filter:
                ends = capability.endpoints()
                if src not in ends and tgt not in ends:
                    continue
            # Last, because `is_cached` stats the filesystem.
            if ceiling is not None and capability.size_mb > ceiling \
                    and not capability.is_cached:
                continue
            sizes.add(capability.size_mb)
        return sorted(sizes)

    def _search(self, src: str, tgt: str, max_hops: int, prefer: str,
                short_circuit: bool, index: _Index,
                fallback: bool) -> Tuple[List[Route], Optional[int]]:
        """Enumerate under the cap, then above it only if that found nothing.

        Returns the routes and the waived cap, ``None`` when it held.
        """
        found = self._enumerate(src, tgt, max_hops, prefer, short_circuit,
                                index)
        if found or not fallback:
            return found, None
        return self._escalate(src, tgt, max_hops, prefer, short_circuit, index)

    def _escalate(self, src: str, tgt: str, max_hops: int, prefer: str,
                  short_circuit: bool, index: _Index, clean_only: bool = False
                  ) -> Tuple[List[Route], Optional[int]]:
        """The oversized half of :meth:`_search`.

        ``clean_only``: a step counts only if it adds a route with no flagged hop.
        """
        accepted = _has_clean_route if clean_only else bool
        steps = self._fallback_steps(index, src, tgt, max_hops)
        if not steps:
            return [], None
        ceiling = self._fallback_ceiling()
        widest = self._index_for(steps[-1], index.count_cached_as_free,
                                 ceiling)
        at_widest = self._enumerate(src, tgt, max_hops, prefer, short_circuit,
                                    widest)
        if not accepted(at_widest):
            return [], None
        for step in steps[:-1]:
            wider = self._index_for(step, index.count_cached_as_free, ceiling)
            found = self._enumerate(src, tgt, max_hops, prefer, short_circuit,
                                    wider)
            if accepted(found):
                return found, index.max_model_mb
        return at_widest, index.max_model_mb

    def _search_endpoints(self, src: str, tgt: str, max_hops: int, prefer: str,
                          short_circuit: bool, index: _Index, fallback: bool,
                          bare: Tuple[bool, bool] = (True, True)
                          ) -> Tuple[List[Route], Optional[int]]:
        """:meth:`_search` over the pair, its :meth:`_regional_fallbacks`, then
        its :meth:`_default_region_fallbacks` (only if the first group has no
        route, and only for endpoints sent bare).

        Every pair is tried within the cap before any is escalated, so `es-ES`
        under a 500 MB cap is served as `es` by a small model. On escalation the
        pair with the smallest largest model wins, the exact pair on a tie.
        Flagged routes are held back while the escalation looks for a clean one.
        """
        converter = self._variant_converter(tgt, index)
        if converter is not None and src != converter.pair[0]:
            found, waived = self._search_endpoints(
                src, converter.pair[0], max_hops, prefer, short_circuit, index,
                fallback, bare)
            last = self._hop(converter, *converter.pair)
            return [replace(route, tgt=tgt, hops=route.hops + (last,))
                    for route in found], waived
        for pairs in ([(src, tgt)] + self._regional_fallbacks(src, tgt),
                      self._default_region_fallbacks(src, tgt, *bare)):
            held: List[Route] = []
            for pair_src, pair_tgt in pairs:
                found = self._enumerate(pair_src, pair_tgt, max_hops, prefer,
                                        short_circuit, index)
                if found and (not fallback or _has_clean_route(found)):
                    return found, None
                held = held or found
            if not fallback:
                continue
            escalated = []
            for pair_src, pair_tgt in pairs:
                found, waived = self._escalate(pair_src, pair_tgt, max_hops,
                                               prefer, short_circuit, index,
                                               clean_only=bool(held))
                if found:
                    largest = min(max(hop.size_mb for hop in route.hops)
                                  for route in found)
                    escalated.append((largest, len(escalated), found, waived))
            if escalated:
                _, _, found, waived = min(escalated, key=lambda item: item[:2])
                return found, waived
            if held:
                return held, None
        return [], None

    @staticmethod
    def _variant_converter(tgt: str, index: _Index) -> Optional[Capability]:
        """The rule-based model that rewrites a language into its variant ``tgt``
        (`pt` -> `pt-PT`), or ``None``.

        Such a model edits text that is already in the language. So the search
        finds the best route to the language under the caller's ``max_hops``
        and adds the converter after it, outside the hop count.
        """
        language = tgt.split("-")[0]
        for cap in index.bilingual.get((language, tgt), ()):
            if cap.arch == "rules":
                return cap
        return None

    def _variety_route(self, converter: Capability, prefer: str,
                       max_hops: int) -> Route:
        return Route(src=converter.pair[0], tgt=converter.pair[1],
                     hops=(self._hop(converter, *converter.pair),),
                     prefer=prefer, max_hops=max_hops,
                     pivot_basis=self.pivot_ranking)

    def _fallback_on(self, oversize_fallback: Optional[bool],
                     max_model_mb: Union[int, None, "_Unset"] = UNSET) -> bool:
        """Whether a call may escalate, after per-call overrides.

        A cap the caller set is a filter unless they also asked for the fallback.
        """
        if oversize_fallback is not None:
            return bool(oversize_fallback)
        if self._fallback_follows_cap and not isinstance(max_model_mb, _Unset):
            return False
        return self.oversize_fallback

    # -- introspection ----------------------------------------------------

    @property
    def languages(self) -> FrozenSet[str]:
        """Every language a runnable model within the size cap can read or write.

        With ``oversize_fallback`` on, a language only an oversized model
        reaches is listed too.
        """
        return self._languages_for(self._index, self.oversize_fallback)

    def languages_under(self, max_model_mb: Union[int, None, "_Unset"] = UNSET,
                        count_cached_as_free: Optional[bool] = None,
                        oversize_fallback: Optional[bool] = None
                        ) -> FrozenSet[str]:
        """:attr:`languages` for a cap this graph was not built with."""
        index = self._resolve(max_model_mb, count_cached_as_free)
        return self._languages_for(
            index, self._fallback_on(oversize_fallback, max_model_mb))

    def _languages_for(self, index: _Index, fallback: bool) -> FrozenSet[str]:
        """The languages :meth:`route` reaches against ``index``.

        Steps are nested, so the widest index holds their union.
        """
        if not fallback:
            return index.languages
        steps = self._fallback_steps(index)
        if not steps:
            return index.languages
        widest = self._index_for(steps[-1], index.count_cached_as_free,
                                 self._fallback_ceiling())
        return index.languages | widest.languages

    @property
    def oversized_capabilities(self) -> Tuple[Capability, ...]:
        """Runnable models the size cap left out."""
        return self._index.oversized

    @staticmethod
    def _check_max_hops(max_hops: int) -> int:
        """The constructor's ``max_hops`` check, applied to the per-call override."""
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        return max_hops

    def _node(self, tag: str) -> str:
        """Caller tag -> graph node. Strict about junk."""
        try:
            node = normalize_tag(tag, strict=True)
        except MalformedTagError:
            # The lenient registry path can mint a node no standard knows; it
            # stays addressable by its own name.
            lowered = tag.strip().lower()
            if lowered in self._addressable:
                return lowered
            raise
        if node in self._addressable or "-" not in node \
                or node in NONSTANDARD_TAGS.values():
            return node
        regional = self._closer_region_node(node)
        if regional:
            LOG.debug("%r is not a graph node; routing it as %r", node, regional)
            return regional
        # The graph is keyed on the language subtag, so serve `pt-BR` as `pt`.
        # A script is never dropped: `zh-TW` is `zh-Hant`, `az-Cyrl` is not `az`.
        base = node.split("-")[0]
        target = base if _same_script(node, base) \
            else f"{base}-{likely_script(node)}"
        if target in self._addressable:
            LOG.debug("%r is not a graph node; routing it as %r", node, target)
            return target
        return node

    #: A language subtag followed by a region alone: `es-ES`, `es-419`.
    _REGION_TAG_RE = re.compile(r"^([a-z]{2,3})-(?:[A-Z]{2}|[0-9]{3})$")

    def _closer_region_node(self, node: str) -> Optional[str]:
        """The region node CLDR matching rates closer to ``node`` than the bare
        language, or ``None``: `es-MX` gives `es-419`, `es-GQ` keeps `es`."""
        match = self._REGION_TAG_RE.match(node)
        if not match:
            return None
        base = match.group(1)
        best, best_distance = None, lang_distance(node, base)
        for candidate in self._addressable:
            found = self._REGION_TAG_RE.match(candidate)
            if found and found.group(1) == base:
                distance = lang_distance(node, candidate)
                if distance < best_distance:
                    best, best_distance = candidate, distance
        return best

    def _regional_fallbacks(self, src: str, tgt: str) -> List[Tuple[str, str]]:
        """Endpoint pairs to try when ``src -> tgt`` has no route.

        Drops a region the models do not distinguish, the source's first, then
        the target's, then both. Keeps a region whose default script differs
        from its language's (`az-RU`), and any script, variant or private-use
        subtag (`sr-Latn`, `ext-PT-x-barranco`).
        """
        def base(node: str) -> str:
            match = self._REGION_TAG_RE.match(node)
            if match and match.group(1) in self._addressable \
                    and _same_script(node, match.group(1)):
                return match.group(1)
            return node

        out: List[Tuple[str, str]] = []
        for pair in ((base(src), tgt), (src, base(tgt)), (base(src), base(tgt))):
            if pair != (src, tgt) and pair[0] != pair[1] and pair not in out:
                out.append(pair)
        return out

    def _default_region_fallbacks(self, src: str, tgt: str,
                                  bare_src: bool = True, bare_tgt: bool = True
                                  ) -> List[Tuple[str, str]]:
        """Endpoint pairs to try after :meth:`_regional_fallbacks` found nothing.

        A bare language is tried at its default region (`es` as `es-ES`) when
        that node exists and keeps the language and its script (`yue-CN` is
        Simplified, so `yue` never takes it). An endpoint sent with a region
        keeps its node.
        """
        def regional(node: str, bare: bool) -> str:
            if not bare:
                return node
            default = with_default_region(node)
            match = self._REGION_TAG_RE.match(default)
            if match and match.group(1) == node and default in self._addressable \
                    and likely_script(default) == likely_script(node):
                return default
            return node

        out: List[Tuple[str, str]] = []
        for pair in ((regional(src, bare_src), tgt), (src, regional(tgt, bare_tgt)),
                     (regional(src, bare_src), regional(tgt, bare_tgt))):
            if pair != (src, tgt) and pair[0] != pair[1] and pair not in out:
                out.append(pair)
        return out

    def capabilities_for(self, src: str, tgt: str,
                         index: Optional[_Index] = None) -> List[Capability]:
        """Every model that does this pair in one hop, best first."""
        index = index or self._index
        cands = list(index.bilingual.get((src, tgt), ()))
        cands += [c for c in index.multilingual if c.covers(src, tgt)]
        return sorted(cands, key=lambda c: self._cap_key(c, src, tgt))

    @staticmethod
    def _cap_key(cap: Capability, src: str, tgt: str) -> tuple:
        # Unflagged, dedicated, the pair's specialist, recent, permissive, small.
        # Needs src/tgt because "specialist" is a claim about one pair.
        return (cap.flagged, 0 if cap.dedicated else 1,
                0 if is_specialist_for(cap.provenance_org, src, tgt) else 1,
                _recency_sort_value(cap.release_date),
                cap.tier_rank, cap.size_mb, cap.model_id)

    # -- pivots -----------------------------------------------------------

    def _pivot_candidates(self, src: str, tgt: str,
                          index: Optional[_Index] = None) -> List[str]:
        """Bounded, ordered pivot list: regional pivots of tgt then src, the
        preference list, then dedicated-edge endpoints.

        A language reachable only through a multilingual model is excluded,
        since the model that covers the direct pair cannot improve on itself.
        """
        index = index or self._index
        ordered: List[str] = []
        seen = {src, tgt}

        def add(lang: str) -> None:
            if lang not in seen and lang in index.languages:
                seen.add(lang)
                ordered.append(lang)

        for lang in REGIONAL_PIVOTS.get(tgt, ()):
            add(lang)
        for lang in REGIONAL_PIVOTS.get(src, ()):
            add(lang)
        for lang in self.pivot_preference:
            add(lang)
        for lang in index.dedicated_endpoints:
            add(lang)
        if self.pivot_ranking == "phonological":
            ordered = self._rank_phonologically(src, tgt, ordered)
        return ordered

    @staticmethod
    def _rank_phonologically(src: str, tgt: str,
                             ordered: List[str]) -> List[str]:
        """Reorder candidates by ``src->pivot->tgt`` phonological distance.

        The score is ``(worst leg, sum of legs, table index)``. The worse leg
        bounds quality, so a pivot close to the source cannot hide a bad second
        leg (sum alone would rank ``gl`` before ``en`` for ``es->ru``). A pivot
        with no distance sorts after every scored one, in table order. The
        candidate set is unchanged.
        """
        def key(item: Tuple[int, str]) -> tuple:
            index, lang = item
            first = _distance.pair_distance(src, lang)
            second = _distance.pair_distance(lang, tgt)
            if first is None or second is None:
                return (1, float(index), 0.0, index)
            return (0, max(first, second), first + second, index)

        return [lang for _, lang in sorted(enumerate(ordered), key=key)]

    # -- route enumeration ------------------------------------------------

    def _legs(self, src: str, tgt: str,
              index: Optional[_Index] = None) -> List[Capability]:
        """At most one dedicated and one multilingual candidate for a leg."""
        index = index or self._index
        best: List[Capability] = []
        dedicated = index.bilingual.get((src, tgt), ())
        if dedicated:
            best.append(min(dedicated, key=lambda c: self._cap_key(c, src, tgt)))
        multi = [c for c in index.multilingual if c.covers(src, tgt)]
        if multi:
            best.append(min(multi, key=lambda c: self._cap_key(c, src, tgt)))
        return best

    @staticmethod
    def _hop(cap: Capability, src: str, tgt: str) -> Hop:
        return Hop(model_id=cap.model_id, src=src, tgt=tgt, arch=cap.arch,
                   license=cap.license, license_tier=cap.license_tier,
                   size_mb=cap.size_mb, dedicated=cap.dedicated,
                   specialist=is_specialist_for(cap.provenance_org, src, tgt),
                   provenance_org=cap.provenance_org,
                   release_date=cap.release_date, flagged=cap.flagged)

    def _enumerate(self, src: str, tgt: str, max_hops: int, prefer: str,
                   short_circuit: bool, index: _Index) -> List[Route]:
        routes: List[Route] = []

        for cap in self.capabilities_for(src, tgt, index):
            routes.append(Route(src, tgt, (self._hop(cap, src, tgt),),
                                prefer=prefer, max_hops=max_hops,
                                pivot_basis=self.pivot_ranking))

        # An unflagged direct route cannot lose under fewest_hops, so skip pivots.
        if short_circuit and prefer == "fewest_hops" \
                and _has_clean_route(routes):
            return routes
        if max_hops < 2:
            return routes

        direct_multi = {c.model_id for c in index.multilingual
                        if c.covers(src, tgt)}
        pivots = self._pivot_candidates(src, tgt, index)

        rank_of = {lang: i for i, lang in enumerate(pivots)}
        paths = itertools.chain.from_iterable(
            itertools.permutations(pivots, n) for n in range(1, max_hops))
        legs_of: Dict[Tuple[str, str], List[Capability]] = {}
        for path in paths:
            nodes = (src,) + path + (tgt,)
            pivot_rank = tuple(rank_of[p] for p in path)
            legs = [legs_of[edge] if edge in legs_of
                    else legs_of.setdefault(edge, self._legs(*edge, index))
                    for edge in zip(nodes, nodes[1:])]
            if any(not leg for leg in legs):
                continue
            for combo in itertools.product(*legs):
                ids = {c.model_id for c in combo}
                # Pivoting inside one model that does the pair directly is worse.
                if len(ids) == 1 and ids & direct_multi:
                    continue
                hops = tuple(self._hop(cap, a, b)
                             for cap, a, b in zip(combo, nodes, nodes[1:]))
                routes.append(Route(src, tgt, hops, prefer=prefer,
                                    max_hops=max_hops, pivot_rank=pivot_rank,
                                    pivot_basis=self.pivot_ranking))
        return routes

    # -- public API -------------------------------------------------------

    def routes(self, src: str, tgt: str, max_hops: Optional[int] = None,
               prefer: Optional[str] = None,
               limit: Optional[int] = None,
               max_model_mb: Union[int, None, "_Unset"] = UNSET,
               count_cached_as_free: Optional[bool] = None,
               oversize_fallback: Optional[bool] = None) -> List[Route]:
        """Every viable route, best first under the active policy.

        At most ``limit`` routes (default ``max_routes``). Each leg of a
        multi-hop route keeps its best dedicated and best multilingual
        candidate. Returns ``[]`` where :meth:`route` raises.
        """
        raw_src, raw_tgt = src, tgt
        bare = (_is_bare(src), _is_bare(tgt))
        src, tgt = self._node(src), self._node(tgt)
        prefer = prefer or self.prefer
        max_hops = self._check_max_hops(
            self.max_hops if max_hops is None else max_hops)
        limit = self.max_routes if limit is None else limit
        index = self._resolve(max_model_mb, count_cached_as_free)
        converter = self._variety_converters.get(
            (_exact(raw_src), _exact(raw_tgt)))
        if converter is not None:
            return [self._variety_route(converter, prefer, max_hops)]
        if src == tgt:
            return []
        fallback = self._fallback_on(oversize_fallback, max_model_mb)
        found, waived = self._search_endpoints(src, tgt, max_hops, prefer,
                                               short_circuit=False, index=index,
                                               fallback=fallback, bare=bare)
        if waived is not None:
            found = [replace(r, waived_size_cap=waived) for r in found]
        found.sort(key=lambda r: _route_key(r, prefer))
        # Different pivot orders can produce the same hop chain.
        out, seen = [], set()
        for route in found:
            sig = tuple((h.model_id, h.src, h.tgt) for h in route.hops)
            if sig in seen:
                continue
            seen.add(sig)
            out.append(self._note_request(route, raw_tgt, tgt, index))
            if len(out) >= limit:
                break
        return out

    def route(self, src: str, tgt: str, max_hops: Optional[int] = None,
              prefer: Optional[str] = None,
              max_model_mb: Union[int, None, "_Unset"] = UNSET,
              count_cached_as_free: Optional[bool] = None,
              oversize_fallback: Optional[bool] = None) -> Route:
        """The best route, or raise :class:`NoRouteError`.

        The size-budget arguments override the graph's own for this call;
        ``max_model_mb=None`` lifts the budget.
        """
        raw_src, raw_tgt = src, tgt
        bare = (_is_bare(src), _is_bare(tgt))
        src, tgt = self._node(src), self._node(tgt)
        prefer = prefer or self.prefer
        max_hops = self._check_max_hops(
            self.max_hops if max_hops is None else max_hops)
        exact = (_exact(raw_src), _exact(raw_tgt))
        converter = self._variety_converters.get(exact)
        if converter is not None:
            return self._variety_route(converter, prefer, max_hops)
        if src == tgt:
            blocked = [cap for cap in self.unrunnable_capabilities
                       if cap.pair == exact and "-" in exact[0]]
            if blocked:
                raise NoRouteError(
                    f"no route from {raw_src!r} to {raw_tgt!r} -- {blocked[0].model_id} "
                    f"cannot be run: {blocked[0].unrunnable_because}")
            raise NoRouteError(
                f"source and target are the same language ({src!r}); nothing to translate")
        index = self._resolve(max_model_mb, count_cached_as_free)
        fallback = self._fallback_on(oversize_fallback, max_model_mb)
        found, waived = self._search_endpoints(src, tgt, max_hops, prefer,
                                               short_circuit=True, index=index,
                                               fallback=fallback, bare=bare)
        if not found:
            raise NoRouteError(
                f"no route from {raw_src!r} to {raw_tgt!r} within "
                f"{max_hops} hop(s)"
                f"{self._why_not(src, tgt, max_hops, prefer, index, fallback=fallback)}"
                f"{self._barred_hint(src, tgt)}"
                f"{self._related_hint(src, tgt)}")
        best = min(found, key=lambda r: _route_key(r, prefer))
        if waived is not None:
            best = replace(best, waived_size_cap=waived)
        return self._note_request(best, raw_tgt, tgt, index)

    def _note_request(self, route: Route, raw_tgt: str, node: str,
                      index: _Index) -> Route:
        """Set :attr:`Route.requested_tgt` when ``route.tgt`` says less than
        the caller asked for.

        A target is served exactly when CLDR rates it equal to the node
        (`es-ES` and `es`), or when the last model writes it through its own
        regional token (`pt-BR`). ``node`` is the graph node of the request;
        when the route ends elsewhere, the hint names the model for ``node``.
        """
        requested = _exact(raw_tgt)
        if requested == route.tgt \
                or requested in self._by_model[route.hops[-1].model_id].regional_targets \
                or lang_distance(requested, route.tgt) == 0:
            return route
        hint = ""
        if node != route.tgt:
            hint = self._regional_hint(route.src, node, index)
        return replace(route, requested_tgt=requested, regional_hint=hint)

    def _regional_hint(self, src: str, node: str, index: _Index) -> str:
        """Name a model that writes ``node`` from ``src`` but that the size
        cap, a licence filter or the cache rule left out."""
        oversized = [cap for cap in index.oversized if cap.covers(src, node)]
        if oversized:
            cap = min(oversized, key=lambda c: (c.size_mb, c.model_id))
            return (f"{cap.model_id} ({cap.size_mb} MB) writes {node}, above "
                    f"the {index.max_model_mb} MB size cap; pass max_model_mb=None")
        return (self._excluded_hint(src, node)
                + self._uncached_hint(src, node)).removeprefix(" -- ")

    def _why_not(self, src: str, tgt: str, max_hops: int, prefer: str,
                 index: _Index, fallback: bool = False) -> str:
        """Name the constraint that blocked the route, on the failure path only.

        Probes each cap on its own: the hop cap (one more hop under the same
        budget) and the size cap (no budget within the same hops). Both are
        reported when both hold. Otherwise the pair is uncovered and the
        licence, cache and runnability hints say what covers it elsewhere. The
        hop probe starts from ``max_hops=1`` only, so a miss stays cheap, and
        neither cap is traded for the other on the caller's behalf.
        """
        hint = ""
        if max_hops == 1:
            hint += " (max_hops=1: only direct models were considered)"
            if self._enumerate(src, tgt, 2, prefer, short_circuit=True,
                               index=index):
                hint += "; a 2-hop route exists, so raise max_hops to use it"
        if fallback:
            # The fallback already waived `max_model_mb`, so naming it
            # would point at a knob that is off for this case.
            ceiling = self._download_ceiling_hint(src, tgt, max_hops, prefer,
                                                  index)
            if ceiling:
                return hint + ceiling
            if hint:
                return hint
            return (self._excluded_hint(src, tgt)
                    + self._uncached_hint(src, tgt)
                    + self._unrunnable_hint(src, tgt))
        if index.oversized:
            uncapped = self._index_for(None, True)
            if self._enumerate(src, tgt, max_hops, prefer, short_circuit=True,
                               index=uncapped):
                blocking = sorted({
                    f"{cap.model_id} ({cap.size_mb} MB)"
                    for cap in index.oversized
                    if self._could_serve(cap, src, tgt, uncapped, max_hops)})
                return hint + (
                    f" -- the {index.max_model_mb} MB size cap (max_model_mb) "
                    f"excluded the model(s) that would serve this: "
                    f"{', '.join(blocking)}. Raise the cap, allow more hops so "
                    f"smaller models can be chained, or prefetch the model so "
                    f"the download is already paid for")
        if hint:
            return hint
        return (self._excluded_hint(src, tgt)
                + self._uncached_hint(src, tgt)
                + self._unrunnable_hint(src, tgt))

    def _download_ceiling_hint(self, src: str, tgt: str, max_hops: int,
                               prefer: str, index: _Index) -> str:
        """Name the download budget when it, not the size cap, blocked a pair.

        Only with ``oversize_fallback`` on, where the cap was already waived and
        :meth:`_fallback_steps` refuses to go past ``LINGUONNX_MAX_DOWNLOAD_MB``.
        Advising a higher ``max_model_mb`` would make the route appear and then
        fail with ``DownloadTooLargeError``. A cached model is never named,
        because the budget is checked only for a missing file.
        """
        ceiling = self._fallback_ceiling()
        if ceiling is None:
            return ""
        uncapped = self._index_for(None, index.count_cached_as_free)
        if not self._enumerate(src, tgt, max_hops, prefer, short_circuit=True,
                               index=uncapped):
            return ""  # genuinely uncovered; not a budget question at all
        blocking = sorted({
            f"{cap.model_id} ({cap.size_mb} MB)"
            for cap in index.oversized
            if cap.size_mb > ceiling and not cap.is_cached
            and self._could_serve(cap, src, tgt, uncapped, max_hops)})
        if not blocking:
            return ""
        return (
            f" -- the {index.max_model_mb} MB size cap (max_model_mb) was "
            f"already waived for this pair (oversize_fallback), but the "
            f"{ceiling} MB download budget (LINGUONNX_MAX_DOWNLOAD_MB) still "
            f"excludes the only model(s) that would serve it: "
            f"{', '.join(blocking)}. Raise LINGUONNX_MAX_DOWNLOAD_MB, or "
            f"prefetch the model so no download is needed; raising "
            f"max_model_mb will not help")

    def _could_serve(self, cap: Capability, src: str, tgt: str,
                     uncapped: _Index, max_hops: int) -> bool:
        """Whether an excluded model is on a route that lifting the cap allows."""
        if cap.covers(src, tgt):
            return True
        found = self._enumerate(src, tgt, max_hops, self.prefer,
                                short_circuit=False, index=uncapped)
        return any(cap.model_id in route.model_ids for route in found)

    def _barred_hint(self, src: str, tgt: str) -> str:
        """Quote the language flags that removed this pair's edges."""
        flags = sorted(
            {f"{cap.model_id} covers {lang} but is flagged: {barred[lang]}"
             for cap in self.capabilities
             for lang, barred in ((src, cap.barred_sources),
                                  (tgt, cap.barred_targets))
             if lang in barred})
        return f" -- {'; '.join(flags)}" if flags else ""

    def _hint_pairs(self, src: str, tgt: str) -> List[Tuple[str, str]]:
        """The pair and its forms without a region subtag, for the failure hints.

        A filtered-out model is not in the graph, so :meth:`_regional_fallbacks`
        cannot see its language; `kab-DZ` must still find the `kab` model.
        """
        def base(tag: str) -> str:
            match = self._REGION_TAG_RE.match(tag)
            if match and _same_script(tag, match.group(1)):
                return match.group(1)
            return tag
        return list(dict.fromkeys([(src, tgt), (base(src), tgt),
                                   (src, base(tgt)), (base(src), base(tgt))]))

    def _related_hint(self, src: str, tgt: str) -> str:
        """Name the :data:`RELATED_LANGUAGES` of an endpoint that no model names.

        A member of a macrolanguage reads the row of the macrolanguage: `rwr`
        is in `mwr`. A tag that a filtered-out model names gets the hint of
        that filter, not this one.
        """
        named = set(self._addressable)
        for cap, _ in self.excluded_capabilities:
            named |= cap.endpoints()
        for cap in (*self.uncached_capabilities, *self.unrunnable_capabilities):
            named |= cap.endpoints()
        hint = ""
        for tag in dict.fromkeys((src, tgt)):
            if tag in named:
                continue
            language = tag.split("-")[0]
            if language not in RELATED_LANGUAGES \
                    and language_scope(parent(language) or "") == "macrolanguage":
                language = parent(language)
            related = [node for node in RELATED_LANGUAGES.get(language, ())
                       if node in self._addressable]
            if related:
                hint += (f" -- no model names {tag!r}; the same language "
                         f"group has {', '.join(map(repr, related))}")
        return hint

    def _excluded_hint(self, src: str, tgt: str) -> str:
        """Say so when a selection filter (non-commercial licence) is the blocker."""
        pairs = self._hint_pairs(src, tgt)
        covering: Dict[str, List[str]] = {}
        for cap, hint in self.excluded_capabilities:
            if any(cap.covers(*pair) for pair in pairs):
                covering.setdefault(hint, []).append(cap.model_id)
        return "".join(f" -- {hint.format(', '.join(sorted(ids)))}"
                       for hint, ids in sorted(covering.items()))

    def _uncached_hint(self, src: str, tgt: str) -> str:
        """Say so when only an uncached model covers the pair and ``fetch_on_demand`` is off."""
        pairs = self._hint_pairs(src, tgt)
        covering = sorted({f"{cap.model_id} ({cap.size_mb} MB)"
                           for cap in self.uncached_capabilities
                           if any(cap.covers(*pair) for pair in pairs)})
        if not covering:
            return ""
        return (f" -- model(s) cover this pair but are not cached and "
                f"fetch_on_demand is off: {', '.join(covering)}; prefetch "
                f"them (linguonnx.model_manager.prefetch) or pass "
                f"fetch_on_demand=True to download on the request path")

    def _unrunnable_hint(self, src: str, tgt: str) -> str:
        """Say so when only a model nothing can run covers the pair."""
        pairs = self._hint_pairs(src, tgt)
        blocked = [cap for cap in self.unrunnable_capabilities
                   if any(cap.covers(*pair) for pair in pairs)]
        if not blocked:
            return ""
        covering = sorted({cap.model_id for cap in blocked})
        reasons = sorted({cap.unrunnable_because for cap in blocked})
        return (f" -- model(s) cover this pair but cannot be run: "
                f"{', '.join(covering)} ({'; '.join(reasons)})")

    def can_translate(self, src: str, tgt: str, max_hops: Optional[int] = None,
                      max_model_mb: Union[int, None, "_Unset"] = UNSET,
                      count_cached_as_free: Optional[bool] = None,
                      oversize_fallback: Optional[bool] = None) -> bool:
        """Whether :meth:`route` succeeds and the route can execute."""
        try:
            self.route(src, tgt, max_hops=max_hops,
                       max_model_mb=max_model_mb,
                       count_cached_as_free=count_cached_as_free,
                       oversize_fallback=oversize_fallback)
            return True
        except NoRouteError:
            return False

    # -- validation of a caller-supplied route ----------------------------

    def validate_route(self, route: Route) -> Route:
        """Check a hand-built :class:`Route` before it runs verbatim.

        A directional model accepts both tags of a backwards hop and silently
        translates the trained way, so each hop must be covered by a runnable
        model in this graph and the chain must connect. Raises
        :class:`InvalidRouteError`; returns the route.
        """
        if not route.hops:
            raise InvalidRouteError("route has no hops")
        for hop in route.hops:
            cap = self._by_model.get(hop.model_id)
            if cap is None:
                raise InvalidRouteError(
                    f"{hop.model_id!r} is not a model in this graph")
            if not cap.is_runnable:
                raise InvalidRouteError(
                    f"{hop.model_id} cannot be run: {cap.unrunnable_because}")
            if not cap.covers(hop.src, hop.tgt):
                raise InvalidRouteError(
                    f"{hop.model_id} does not translate "
                    f"{hop.src!r} -> {hop.tgt!r}; running it anyway would "
                    f"produce fluent text in the wrong language")
        for first, second in zip(route.hops, route.hops[1:]):
            if first.tgt != second.src:
                raise InvalidRouteError(
                    f"hop {first} ends in {first.tgt!r} but the next hop "
                    f"starts from {second.src!r}")
        if route.hops[0].src != route.src or route.hops[-1].tgt != route.tgt:
            raise InvalidRouteError(
                f"route says {route.src!r} -> {route.tgt!r} but its hops go "
                f"{route.hops[0].src!r} -> {route.hops[-1].tgt!r}")
        return route
