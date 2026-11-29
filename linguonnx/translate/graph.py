"""Routing layer: which model (or chain of models) translates src -> tgt.

The graph is *not* a materialised pair list. Nodes are BCP-47 language tags,
and an edge is a **capability**: a claim by one model that it can translate
some set of directions.

- A **bilingual** model (Marian / opus-mt) is one directed edge, ``en -> pt``.
- A **multilingual** model (M2M100, NLLB) is a *covering set*: it declares the
  languages it knows and is any-to-any inside that set. NLLB's 202 languages
  would be 40602 directed edges if written out; instead the set is stored once
  and expanded lazily when a pair is resolved.

:meth:`TranslationGraph.route` returns a :class:`Route`, an ordered list of
:class:`Hop` objects. Nothing here loads a model or translates anything.

Coverage and runnability
------------------------

A capability claims languages; it also says whether this library can *run* the
model at all. Some registered architectures need a preprocessing pipeline that
is not vendored, and ``translate()`` raises for them. Those capabilities are
excluded from routing, so :meth:`TranslationGraph.can_translate`,
:meth:`TranslationGraph.route` and :attr:`TranslationGraph.languages` answer
for the same models ``translate()`` will use - a ``True`` followed by
``NotImplementedError`` is worse than a ``False``, because the caller asked
first. Which models those are is registry data, never a list of architecture
names here: see :func:`entry_runnability`.

Size budget
-----------

``max_model_mb`` bounds the size of a single model on a route. A capability
over the budget is excluded the same way an unrunnable one is - kept for the
error message, absent from :meth:`TranslationGraph.route`,
:meth:`TranslationGraph.routes`, :meth:`TranslationGraph.can_translate` and
:attr:`TranslationGraph.languages` - so a pair that one 4.9 GB multilingual
model served in one hop is served by a chain of small bilingual models instead
of failing.

The budget is on the **download**, so ``count_cached_as_free=True`` (the
default) exempts a model already in the local cache: refusing something that
costs no fetch would lose coverage and save nothing. Set it false to bound the
model rather than the fetch. Both are per-call overridable, like ``max_hops``.

Every structure the search reads is derived in :func:`_build_index`, from one
capability list, so the budget cannot be applied at some points of the search
and forgotten at others - which is how ``endpoints()`` and ``covers()`` once
came to disagree.

Oversize fallback
-----------------

``oversize_fallback=True`` turns the budget from a **filter** into a
**preference**: a pair a model under the cap can serve is served by that
model, and a pair *nothing* under the cap can serve falls back to the
smallest oversized model that does, rather than failing.

Left unset, the fallback follows who chose the cap. The library's own
:data:`~linguonnx.limits.DEFAULT_MAX_MODEL_MB` is a preference, so it is on. A
cap from ``max_model_mb=`` or ``LINGUONNX_MAX_MODEL_MB`` is a filter, so it is
off: a budget set for a metered link or a small disk outranks anything the
library infers.

The filter semantics alone force a choice nobody wants to make. The long tail
of languages exists only inside a few very large multilingual models - MADLAD
(4945 MB), NLLB (1866 MB), M2M100-418M (1207 MB) - so a 500 MB cap that
excludes them outright drops routable languages from 606 to 255 on the
default registry with an empty cache (``test_translate_registry_numbers.py``
pins both numbers). Lifting the cap instead lets those same models win pairs
that a 157 MB ``opus-mt`` pair already served, because "one multilingual hop"
outranks "two dedicated hops" under ``prefer="fewest_hops"`` and a 1.8 GB
bilingual model outranks nothing at all under ``prefer="dedicated"``. Neither
knob position is right, because the cap was never really about
*which model is best* - it is about not paying
multi-gigabyte session-load latency for a pair that does not need it.

So the fallback is:

**Per request, never global.**
    The wider search runs only for the pair that came back empty. A pair with
    a route under the cap never sees the oversized models at all, so nothing
    oversized can re-enter ranking and beat a small model that already works.

**Smallest sufficient, by construction.**
    The fallback does not lift the cap; it *raises* it, one step at a time,
    through the distinct sizes of the oversized models that touch ``src`` or
    ``tgt`` (every model on a route from ``src`` to ``tgt`` must touch one of
    them, so that list is complete), ascending, and stops at the first size
    that yields a route. A pair served by both NLLB and MADLAD gets NLLB
    without any change to the cost model - the smaller index is simply
    searched first. See :meth:`TranslationGraph._fallback_steps`.

**Per model, not per route.**
    The cap bounds one model, and so does the fallback. A two-hop chain of
    two 200 MB models is found by the *capped* search under a 500 MB cap and
    wins, even though its total is 400 MB and even though a 3469 MB two-hop
    chain of oversized models also exists: the oversized chain is never
    enumerated, because the capped search did not come back empty. This is
    deliberate. Session load time - the thing the cap is really bounding - is
    paid per model, per hop, and a chain of small models pays it in small
    pieces that the model cache can actually hold.

**Bounded above by the download budget.**
    The escalation never admits a model the downloader would then refuse
    (``LINGUONNX_MAX_DOWNLOAD_MB``, default 8192 MB), so routing keeps
    agreeing with what ``ensure_model_files`` will fetch. A fallback that
    routed through a 9294 MB model and then raised ``DownloadTooLargeError``
    would trade one confusing failure for another.

**Visible.**
    A route that used the exception carries :attr:`Route.waived_size_cap` -
    the cap it was allowed past - and says so in ``str(route)``. A silent
    exception to a limit the operator configured is indistinguishable from
    the limit not working.

Because a fallback exists, ``count_cached_as_free`` defaults to ``False``
when ``oversize_fallback`` is on. The exemption for an already-downloaded
model is right when the cap is a *download* budget, and wrong when it is a
load-latency budget: on a warm cache every model is cached, so the cap would
exempt everything and do nothing at all. Pass it explicitly to override.

Cost model
----------

Every candidate route is scored by a **tuple**, and the policy decides the
order of the tuple's elements, not which code path runs. Two policies ship:

``prefer="fewest_hops"`` (default)
    ``(n_hops, n_multilingual_hops, n_non_specialist_hops, recency,
    licence_tier, total_size_mb, model_ids)``
``prefer="dedicated"``
    ``(n_multilingual_hops, n_hops, n_non_specialist_hops, recency,
    licence_tier, total_size_mb, model_ids)``

Under ``fewest_hops`` a single multilingual hop always beats a two-hop
bilingual chain. Under ``dedicated`` the two-hop chain of dedicated bilingual
models wins instead. Which is actually better output is **unmeasured** for this
model set; ``fewest_hops`` is the default because it is the conservative
choice - it never doubles latency or compounds error unless asked to.

For the *same* pair at the *same* hop count a dedicated bilingual model always
beats a multilingual one, under both policies.

Specialist provenance and recency
----------------------------------

Two tiers sit between "dedicated beats multilingual" and the pre-existing
licence/size tie-breaks:

``n_non_specialist_hops``
    Counts hops *not* served by the institution :data:`SPECIALIST_MAP` names
    as the owner of the source or target language - HiTZ for Basque, Projecte
    AINA for Catalan, and so on. Lower wins, so a route where the specialist
    institution serves the specialist leg beats an otherwise-identical route
    where a generalist multilingual model does, even though both "cover" the
    pair. This is a tie-break, not a filter: for a specialist outside
    :data:`OUTRANKS_DEDICATED` it only chooses between routes that already
    tied on hop count and dedicated/multilingual status,
    so a generalist is still used - and still wins - when no specialist model
    covers the pair at all, or when the caller pins ``route=``/``models=``.
    See :func:`is_specialist_for` and :data:`SPECIALIST_MAP`; the geographic
    reasoning behind two deliberate overlaps in that table (``ast`` and
    ``an``) is in ``docs/routing.md``, not repeated here as a rule this module
    enforces silently.
``recency``
    Last resort, consulted only once every earlier tier has tied. A more
    recently published upstream model sorts first. "Recently published" is
    the **upstream** model's own creation date (:attr:`Capability.release_date`,
    a hand-curated registry field), never this project's own mirror
    timestamp - re-uploading a mirror does not make the underlying weights
    newer. A capability with no known upstream date sorts as if it were
    infinitely old, so it never wins on recency and never blocks a route that
    has no other reason to fail; see the module docstring in
    ``scripts/sync_registry.py`` for where the date comes from.

Search bounds
-------------

The graph is mostly cliques, so a naive breadth-first search over materialised
nodes would consider ~200 pivots at 2 hops and ~40000 at 3. Two bounds stop
that:

1. Pivot candidates are restricted to the configured pivot-preference list
   plus every language that is an endpoint of a *dedicated* edge. A pivot that
   is only reachable through the same multilingual model that already covers
   the direct pair can never help, so it is pruned.
2. Each leg of a multi-hop route keeps at most its best dedicated candidate and
   its best multilingual candidate, not every model that could serve the leg.

Pivot ranking
-------------

The bounded candidate list is *ordered* by ``pivot_ranking``. ``"table"`` uses
:data:`REGIONAL_PIVOTS` then the preference list; ``"phonological"`` reorders
the same candidates by measured linguistic distance, see
:mod:`linguonnx.translate.distance`. ``"auto"``, the default, picks
phonological when the optional ``orthography2ipa`` package is installed. The
ranking never adds or drops a candidate, so the search bounds above hold either
way, and :attr:`Route.pivot_basis` says which ranking produced a route.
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

from linguatag import (LanguageTagError, lang_distance, likely_script, parse_tag,
                       standardize_lang, with_default_region)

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

    Distinct from :class:`NoRouteError` on purpose. ``"kea"`` with no model to
    serve it and ``"!!!"`` from an unvalidated HTTP query parameter are
    different failures, and answering both with "no route" tells the caller
    their language is unsupported when in fact their input was junk.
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

#: Ordered pivot preference. English is a good pivot for most of the world
#: because that is where the bilingual training data is, but it is a poor
#: pivot inside the Iberian peninsula, where Spanish keeps far more of the
#: morphology and lexicon. The list is data, not policy baked into the search:
#: pass ``pivot_preference=`` to reorder it, and any language that is an
#: endpoint of a dedicated edge is considered as a pivot anyway, just later.
DEFAULT_PIVOT_PREFERENCE: Tuple[str, ...] = ("es", "en", "fr", "de", "ru", "zh", "ar")

#: Languages that prefer a non-English pivot, and which one. Consulted only to
#: reorder the pivot preference for a specific pair; a pivot that is not in the
#: graph is silently skipped.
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


#: Accepted values for ``pivot_ranking``. ``"auto"`` uses phonological
#: distance when :mod:`orthography2ipa` is installed and the curated table
#: order otherwise, so the extra dependency changes quality, never behaviour.
PIVOT_RANKINGS: Tuple[str, ...] = ("auto", "phonological", "table")


#: Graph nodes whose private-use subtag names the language, keyed by their
#: lowercase spellings and kept in their canonical spelling, whatever case the
#: caller writes. Without an entry, the region fallback in
#: :meth:`TranslationGraph._node` turns the Barranquenho key into ``ext``,
#: which is Extremaduran, whenever the model that serves it cannot run.
#: ``ext-PT-x-barrancos``, whose nine-letter subtag is over the BCP-47 limit of
#: eight, is accepted as input for the same node.
NONSTANDARD_TAGS: Dict[str, str] = {
    "ext-pt-x-barranco": "ext-PT-x-barranco",
    "ext-pt-x-barrancos": "ext-PT-x-barranco",
}


#: Institution that owns a language, for the specialist-provenance tie-break.
#: Keyed on the graph's own node names (after :func:`normalize_tag`), so an
#: entry here matches the same tag :meth:`TranslationGraph.route` resolves to,
#: script suffixes included where the registry keeps them distinct (Kashmiri
#: ``ks`` vs ``ks-Deva``, Sindhi ``sd`` vs ``sd-Deva``, Manipuri ``mni`` vs
#: ``mni-Mtei``).
#:
#: This is a *default policy*, not a wall: it only ever breaks a tie between
#: routes that already tied on hop count and dedicated/multilingual status
#: (see :func:`is_specialist_for`), and an explicit ``route=`` or
#: ``models=[...]`` from the caller always wins regardless of what is here.
#:
#: Two entries look inconsistent until you read them as *proximity*, not
#: favouritism - both ``ast`` and ``an`` are shipped by two of these
#: institutions, and the one that is geographically adjacent to the language
#: wins:
#:
#: - ``ast`` (Asturian) -> Proxecto Nós, not AINA: Asturian sits on the
#:   Galician continuum (Eonavian / Galician-Asturian across the Navia-Eo),
#:   so the Galician institute is the adjacent one, not the Catalan one.
#: - ``an`` (Aragonese) -> Projecte AINA, not Nós: Aragonese borders
#:   Catalonia and shares the Aragon-Catalan transitional zone, so the
#:   Catalan institute is the adjacent one, not the Galician one.
#:
#: See ``docs/routing.md`` for the full writeup - this comment is the short
#: form, not the only place the rule is written down.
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
    "npi": "AI4Bharat", "ory": "AI4Bharat", "pa": "AI4Bharat",
    "sa": "AI4Bharat", "sat": "AI4Bharat", "sd": "AI4Bharat",
    "sd-Deva": "AI4Bharat", "ta": "AI4Bharat", "te": "AI4Bharat",
    "ur": "AI4Bharat",
    # West-African pairs Masakhane trained and published themselves.
    "bam": "Masakhane", "bbj": "Masakhane", "fon": "Masakhane",
    "ewe": "Masakhane", "mos": "Masakhane",
    # Finno-Ugric/smugri minority languages TartuNLP maintains, distinct from
    # Livonian: liv4ever is the dedicated specialist for `liv` specifically
    # (below), even though TartuNLP's own smugri model also covers it.
    "et": "TartuNLP", "vro": "TartuNLP", "sma": "TartuNLP",
    # Livonian: liv4ever is a smaller, more specific project than TartuNLP's
    # general smugri model, and wins for `liv` even though both cover it.
    "liv": "liv4ever",
}

#: Specialists whose multilingual model a measurement shows better than the
#: dedicated bilingual model for their languages, so under ``fewest_hops`` it
#: outranks the dedicated one. IndicTrans2 dist-200M scores higher on all
#: 16 measured Indic pairs; docs/routing.md holds the chrF table. TartuNLP is
#: not here: its smugri model scores en>et 43.0 and et>en 47.3 against 49.5
#: and 56.0.
OUTRANKS_DEDICATED = frozenset({"AI4Bharat"})


def is_specialist_for(provenance_org: Optional[str], src: str, tgt: str) -> bool:
    """Whether an org is *the* named specialist for either side of a pair.

    Only one side needs to match - a specialist institution's own bilingual
    model into a major pivot language (HiTZ's ``eu -> es``) is still "the
    specialist" for the leg, even though Spanish itself has no single owner.
    ``provenance_org=None`` (the default; most registry entries have no
    specialist claim at all) is never a specialist for anything.
    """
    if not provenance_org:
        return False
    return SPECIALIST_MAP.get(src) == provenance_org \
        or SPECIALIST_MAP.get(tgt) == provenance_org


def _recency_sort_value(release_date: Optional[str]) -> float:
    """Lower sorts first (more recent). Unknown degrades to "infinitely old".

    ``release_date`` is the *upstream* model's own publish date - never this
    project's own HF mirror timestamp, which is always close to "now" and so
    would silently promote whatever was mirrored most recently (see the
    module docstring's "Specialist provenance and recency" section). A date
    this project could not verify is treated as worse than any known date,
    never as a tie with "very recent": it must never win a recency
    comparison it has no evidence for.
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

    Accepts FLORES/GlotLID ``por_Latn`` as readily as ``pt`` or ``POR``, and
    returns the same node name for all of them.

    Two callers with opposite needs share this function, so unparseable input
    has two answers:

    ``strict=False`` (default), the *registry* path
        Return the tag lowercased and log a warning. An exotic model code that
        no standard knows still gets *a* node, which keeps the model routable
        instead of crashing graph construction over one entry.
    ``strict=True``, the *caller-input* path
        Raise :class:`MalformedTagError`. A lowercased pseudo-node matches
        nothing in the graph, so the lenient answer would reach the caller as
        ``NoRouteError`` - "this language is unsupported" - when the truth is
        "this was not a language tag".
    """
    from linguonnx.detect.labels import to_bcp47

    tag = tag.strip()
    if not tag:
        raise MalformedTagError("empty language tag")
    if tag.lower() in NONSTANDARD_TAGS:
        return NONSTANDARD_TAGS[tag.lower()]
    # FLORES/GlotLID spell a script suffix with an underscore ("ace_Arab");
    # NLLB's own registry card and some hand-written registry entries spell
    # the identical shape with a hyphen ("ace-Arab"). Only `to_bcp47` (the
    # underscore path below) knows how to drop a redundant script subtag, so
    # a hyphenated script suffix routed through bare `standardize_lang`
    # instead kept it forever - the same language landing on two permanent
    # graph nodes for no reason but which separator the source used. Unify
    # the separator *only* when the suffix has the shape of an ISO 15924
    # script code (four letters, titlecase), so a genuine BCP-47 region
    # subtag ("fr-CA", "fa-AF", "az-RU") is left untouched.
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


def _is_bare(tag: str) -> bool:
    """True when *tag* names a language with no region, script or variant:
    `es`, `SPA` and `por_Latn` are bare, `es-MX` is not."""
    try:
        return "-" not in normalize_tag(tag, strict=True)
    except MalformedTagError:
        return "-" not in tag.strip()


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def missing_extra_packages(extra: str) -> List[str]:
    """The packages ``linguonnx[extra]`` requires that are not installed.

    Read from the installed package metadata, so ``pyproject.toml`` stays the
    one list of what each extra needs. Without that metadata (linguonnx run
    from a source tree that was never installed) nothing can be checked, and
    the answer is an empty list.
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

    Runnability is **data**, not a list of architecture names kept in this
    module. A model is runnable unless its registry entry says otherwise, so a
    preprocessing pipeline that lands later removes the flag from the registry
    and the model starts routing again with no change here.

    One rule is enforced on top of the flag, because it guards a failure that
    produces fluent output instead of an error: a Marian model that serves
    several targets from one decoder selects the target with a prefix token,
    and with no token it answers in whichever language it likes. Such an entry
    is refused rather than trusted.

    An entry that runs a Python ``callable`` (``module:function``) instead of
    ONNX graphs is runnable only when that module is importable. The entry
    names the optional extra that installs the module, so the reason tells
    the caller what to install.

    Any other entry that names an ``extra`` needs that extra's packages for
    its pre- or post-processing, and is runnable only when all of them are
    installed. Checking here, when the graph is built, keeps such a model out
    of routing. Otherwise it is chosen, downloaded, and then fails with
    ``ImportError`` in the middle of a request.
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
    # A model with no `pair` and only one selectable target - a many-source,
    # one-fixed-target group export, e.g. `opus-mt-tc-big-cat_oci_spa-en`
    # (Catalan/Occitan/Spanish -> English, no `>>xxx<<` token in its
    # vocabulary at all) - has nothing to disambiguate, so it is not held to
    # the token requirement below. `tgt_languages`/`languages` both absent (a
    # `pair`-less, set-less entry would be malformed) counts as ambiguous, not
    # as "no targets to disambiguate".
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
    """Runnability of a model the caller did not state it for.

    A :class:`Capability` built outside the registry (a test, a caller's own
    model) is runnable: only the registry can say otherwise, and it says so on
    the entry.
    """
    from linguonnx.model_manager import list_models

    entry = list_models(kind="translate").get(model_id)
    if entry is None:
        return True, None
    return entry_runnability(entry)


@dataclass(frozen=True)
class Capability:
    """What one model claims it can translate.

    ``pair`` set  -> a bilingual model, exactly one directed edge.
    ``pair`` None, ``src_languages``/``tgt_languages`` both None
                  -> a multilingual model, any-to-any across ``languages``.
    ``pair`` None, ``src_languages``/``tgt_languages`` set
                  -> a *directional* multilingual model: it only translates
                  from the source set into the target set, never backwards.
                  IndicTrans2 ships three such models - ``en-indic`` only goes
                  ``eng_Latn -> {22 Indic tags}``, ``indic-en`` only the
                  reverse, and ``indic-indic`` is symmetric (both sets equal).
                  Treating a one-directional model as any-to-any would let the
                  router propose an impossible hop that fails at runtime.
    ``directions`` set
                  -> the model states its supported edges one by one, and
                  neither a clique nor a source/target split can describe
                  them. An instruction-prefixed model is the case: what it
                  can do is exactly the set of instructions it was trained
                  on, and those do not have to be symmetric. Thalesian's
                  Akkadian models translate and transliterate cuneiform into
                  Latin transliteration but were given no instruction for the
                  reverse, so 5 of the 6 edges over
                  ``{akk, akk-Latn, en}`` exist. Declared as a clique, the
                  router would offer the sixth and `T5TextPrefixPipeline`
                  would raise on it.

    A capability also says whether it can be **run**, not only what it covers.
    Coverage is what the weights know; runnability is whether this library can
    drive them end to end. The two are separate because a model can be a
    correct claim about languages and still have no inference pipeline here.
    ``runnable=None``, the default, means "not stated" and is resolved from the
    registry entry, so :meth:`TranslationGraph.route` and ``translate()`` agree
    without every caller having to look the entry up.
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
    #: Exact ``(src, tgt)`` edges, when the model's coverage is neither a
    #: clique nor a source/target split. Takes precedence over both.
    directions: Optional[FrozenSet[Tuple[str, str]]] = None
    #: ``None`` = not stated, ask the registry. ``True``/``False`` = stated.
    runnable: Optional[bool] = None
    #: Why it cannot run, for the error the caller finally sees.
    unrunnable_reason: Optional[str] = None
    #: Upstream institution that trained/fine-tuned this model - "HiTZ",
    #: "Projecte AINA", "Proxecto Nós", "AI4Bharat", "Masakhane", "TartuNLP",
    #: "liv4ever" - or ``None`` for the common case of no specialist claim
    #: (a plain OPUS-MT/NLLB/M2M100 export). Consulted only against
    #: :data:`SPECIALIST_MAP`, via :func:`is_specialist_for`; it is not a
    #: general "who made this" field and nothing here trusts it for anything
    #: else.
    provenance_org: Optional[str] = None
    #: The **upstream** model's own publish date, ``"YYYY-MM-DD"``, or
    #: ``None`` when this project could not verify one. Never this project's
    #: own HF mirror timestamp - see :func:`_recency_sort_value`.
    release_date: Optional[str] = None
    #: ``"int8"``/``"fp32"``, mirroring the registry entry. Used only by the
    #: quality-flag gap check (int8 trailing its own fp32 counterpart) - see
    #: :mod:`linguonnx.translate.quality`. ``None`` for a capability built
    #: without a registry entry behind it (e.g. in a unit test).
    precision: Optional[str] = None
    #: Measured chrF-vs-FLORES-reference data, or ``None`` when unmeasured.
    #: Same shape as the registry's ``quality`` key; kept as a passthrough
    #: dict rather than modelled field-by-field because nothing here reads
    #: individual subkeys - :mod:`linguonnx.translate.quality` reads the
    #: registry entries directly, not capabilities, so this exists for
    #: introspection (``Capability.quality``) rather than routing logic.
    quality: Optional[Dict] = None
    #: True when the registry's quality data flags this model. A flagged model
    #: serves a pair only when nothing else does.
    flagged: bool = False
    #: ``lang -> reason`` for the languages this model must not write or
    #: read. Its answers there are in another language, so the edge is gone.
    barred_targets: Dict[str, str] = field(default_factory=dict)
    barred_sources: Dict[str, str] = field(default_factory=dict)

    @property
    def is_specialist(self) -> bool:
        """Whether :attr:`provenance_org` is a named specialist for *some*
        language, without reference to a particular pair.

        Route-time ranking uses :func:`is_specialist_for` against a specific
        ``src``/``tgt`` instead - this is exposed for introspection, so a
        caller inspecting the registry can ask "does this model claim any
        specialist provenance at all" without a pair in hand.
        """
        return bool(self.provenance_org) and \
            self.provenance_org in SPECIALIST_MAP.values()

    @property
    def is_cached(self) -> bool:
        """Whether every file this model needs is already on disk.

        Read through the module rather than imported by name, so a caller (or
        a test) that replaces :func:`linguonnx.model_manager.is_cached` is
        honoured.
        """
        from linguonnx import model_manager

        return model_manager.is_cached(self.model_id, kind="translate")

    def within_size_cap(self, max_model_mb: Optional[int],
                        count_cached_as_free: bool = True) -> bool:
        """Whether this model may be used under a per-model size budget.

        The budget is on the **download**, so a model already in the cache
        passes however big it is when ``count_cached_as_free`` is true. Set it
        false to bound the model itself rather than the fetch.
        """
        if max_model_mb is None or self.size_mb <= max_model_mb:
            return True
        return count_cached_as_free and self.is_cached

    @property
    def is_runnable(self) -> bool:
        """Whether :meth:`TranslationModel.translate` can actually execute this."""
        if self.runnable is not None:
            return self.runnable
        return _registry_runnability(self.model_id)[0]

    @property
    def unrunnable_because(self) -> Optional[str]:
        """The reason :attr:`is_runnable` is false, or ``None`` when it is true."""
        if self.is_runnable:
            return None
        if self.runnable is False:
            return self.unrunnable_reason or "no reason recorded"
        return _registry_runnability(self.model_id)[1] or "no reason recorded"

    @property
    def dedicated(self) -> bool:
        """True when the model *is* the pair, rather than covering it."""
        return self.pair is not None

    @property
    def directional(self) -> bool:
        """True for a covering-set model that cannot be run backwards."""
        return self.pair is None and (
            self.src_languages is not None or self.tgt_languages is not None)

    @property
    def tier_rank(self) -> int:
        return LICENSE_TIERS.get(self.license_tier, max(LICENSE_TIERS.values()))

    def covers(self, src: str, tgt: str) -> bool:
        # `src == tgt` is refused for *every* capability shape, bilingual
        # included. A bilingual entry whose two sides are the same language is
        # a group model the generator failed to recognise (`pair: ["itc",
        # "itc"]` for the Italic family model), and without this guard it
        # became a real one-hop edge that answered in whichever family member
        # the decoder preferred.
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
            # Both sides of every declared edge, so `available_languages`
            # cannot disagree with `route` - the same reason the directional
            # branch below unions its two sets.
            return frozenset(lang for edge in self.directions
                             for lang in edge) - barred
        if self.pair is not None:
            return frozenset(self.pair) - barred
        if self.directional:
            # The same fallback :meth:`covers` uses: a capability that declares
            # one side only takes the other from ``languages``. Without the
            # fallback here the graph would serve a hop into a language it does
            # not list, and `available_languages` would disagree with `route`.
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
    #: True when this hop's model is the named specialist (per
    #: :data:`SPECIALIST_MAP`) for ``src`` or ``tgt`` - the fact
    #: :meth:`TranslationGraph.route` used to rank it, kept on the hop so a
    #: caller can see *why* a route won without re-deriving it.
    specialist: bool = False
    #: The org named above, or ``None``. ``specialist`` is ``provenance_org
    #: is not None and (specialist for src or tgt)``; this is kept alongside
    #: it because a model can have provenance without being *the* specialist
    #: for this particular pair (a HiTZ model translating es->fr, say).
    provenance_org: Optional[str] = None
    #: The upstream release date behind the recency tie-break, or ``None``.
    release_date: Optional[str] = None
    #: True when the registry's quality data flags this hop's model.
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

    A Route is always handed back to the caller, so a multi-hop translation is
    never silent: ``len(route.hops) > 1`` says a pivot happened and
    ``route.pivots`` says through what.
    """

    src: str
    tgt: str
    hops: Tuple[Hop, ...]
    prefer: str = "fewest_hops"
    max_hops: int = 2
    #: Position of each pivot in the graph's preference list. Empty for a
    #: direct route. Used to break ties between equally-costed pivots, so a
    #: linguistically closer pivot wins over an alphabetically earlier model id.
    pivot_rank: Tuple[int, ...] = ()
    #: What produced the pivot ordering behind ``pivot_rank``:
    #: ``"phonological"`` (orthography2ipa distances) or ``"table"`` (the
    #: curated :data:`REGIONAL_PIVOTS` plus the preference list). Reported even
    #: on direct routes, where it simply says what *would* have been used.
    pivot_basis: str = "table"
    #: The ``max_model_mb`` this route was allowed past, or ``None`` when it
    #: fits the configured budget. Set only by the ``oversize_fallback``
    #: search, which runs when nothing under the cap covers the pair - so a
    #: non-``None`` value reads "no model under {this} MB could do it". The
    #: exception has to be inspectable: an operator who set a cap and then
    #: measures a multi-second load has to be able to see that the cap was
    #: waived, and why, without re-deriving the search.
    waived_size_cap: Optional[int] = None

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
        """Disk cost of the *distinct* models on the route.

        Differs from :attr:`total_size_mb` when one model serves two hops: it
        is downloaded once, so it is counted once here.
        ``total_size_mb`` stays a per-hop sum because it is a cost proxy in
        the route ranking, where a model used twice really is used twice.
        """
        return sum(size for _, size, _ in self._models())

    @property
    def cached_size_mb(self) -> int:
        """How much of :attr:`models_size_mb` is already on disk.

        Read at the moment it is asked for, so a route inspected after a
        ``prefetch`` reports the new state. Each check is a handful of
        ``stat`` calls; nothing is downloaded and the hub is never contacted.
        """
        return sum(size for _, size, cached in self._models() if cached)

    @property
    def download_size_mb(self) -> int:
        """What running this route would have to fetch, in MB.

        The number a caller comparing two routes from :meth:`routes` actually
        needs: a three-hop chain of models it already holds costs nothing,
        while a one-hop route through a 4.9 GB model it does not costs 4.9 GB.
        Size alone cannot see that difference.
        """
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
        """How many hops were *not* served by the pair's named specialist.

        The specialist-provenance tie-break's own scoring term, kept on the
        route so a caller can inspect it directly rather than recomputing it
        from ``hops``. Zero on a route where every hop is a specialist for
        the language it touches.
        """
        return sum(0 if hop.specialist else 1 for hop in self.hops)

    @property
    def specialist_hops(self) -> Tuple[Hop, ...]:
        """The hops :attr:`n_non_specialist_hops` counted as *not* generic."""
        return tuple(hop for hop in self.hops if hop.specialist)

    def __str__(self) -> str:
        chain = " | ".join(str(h) for h in self.hops)
        waived = ""
        if self.waived_size_cap is not None:
            waived = (f", {self.waived_size_cap} MB size cap waived: "
                      f"nothing under it covers this pair")
        return (f"[{self.src}->{self.tgt}, {self.n_hops} hop(s), "
                f"prefer={self.prefer}{waived}] {chain}")


def _has_clean_route(routes: Sequence[Route]) -> bool:
    """Whether any of ``routes`` runs on unflagged models alone."""
    return any(not route.n_flagged_hops for route in routes)


def _route_key(route: Route, prefer: str) -> tuple:
    """Score a route. Lower sorts first. The policy reorders the tuple only.

    Flagged hops come first under every policy, so a flagged model serves a
    pair only when nothing else does. ``non_specialist`` and ``recency`` sit between the hop-count/dedicated
    tiers and the pre-existing licence/size tie-breaks - see the module
    docstring's "Specialist provenance and recency" section for why they are
    there and not earlier or later. ``recency`` takes the *worst* (oldest, or
    unknown) hop on the route, the same way ``tier`` takes the route's most
    restrictive licence: a route is only as current as its oldest hop.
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


#: Sentinel for "the caller said nothing", where ``None`` is already an
#: answer. ``max_model_mb=None`` means *no cap*, so it cannot double as
#: "inherit", the way ``max_hops=None`` can.
UNSET = _Unset()


@dataclass(frozen=True)
class _Index:
    """The searchable form of one capability set.

    Every structure the search reads is derived here, from one list, so a
    capability cannot be visible to :meth:`TranslationGraph.route` and invisible
    to :attr:`TranslationGraph.languages` (or the reverse). A size cap produces
    a *different index*, not a filter applied at some points of the search and
    forgotten at others.
    """

    bilingual: Dict[Tuple[str, str], List[Capability]]
    multilingual: Tuple[Capability, ...]
    dedicated_endpoints: Tuple[str, ...]
    languages: FrozenSet[str]
    #: Left out by the size cap. Kept, like the unrunnable ones, so the error
    #: can name them.
    oversized: Tuple[Capability, ...]
    #: The budget this index was built under, so an error can quote the cap
    #: that actually applied rather than the graph's own default.
    max_model_mb: Optional[int]
    count_cached_as_free: bool


def _build_index(capabilities: Iterable[Capability],
                 max_model_mb: Optional[int],
                 count_cached_as_free: bool,
                 download_ceiling: Optional[int] = None) -> _Index:
    """Split the registry into what a search may use and what it may not.

    ``download_ceiling`` is the cold-download budget, and it is a *second*,
    per-model filter that the size cap cannot express. The escalation steps
    are sizes, so admitting one cached model above the budget would otherwise
    admit every uncached model of that size or below with it - a route the
    downloader then refuses. Passing the ceiling here re-applies the
    exemption where it belongs, model by model: over the budget and not on
    disk means out, however wide the step.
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
        _route_key(  # validate the policy name eagerly, not on first route()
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
        #: The ranking actually in force, never ``"auto"``.
        self.pivot_ranking = pivot_ranking

        # A capability that cannot be executed is kept for error messages and
        # excluded from everything else. `can_translate` exists so a caller can
        # ask "will this work" before committing, so it has to answer for the
        # same thing `translate` will do, not for what the registry lists.
        self._runnable: Tuple[Capability, ...] = tuple(
            cap for cap in self.capabilities if cap.is_runnable)
        #: Registered but not executable; named in :class:`NoRouteError`.
        self.unrunnable_capabilities: Tuple[Capability, ...] = tuple(
            cap for cap in self.capabilities if not cap.is_runnable)
        #: ``(capability, hint)`` pairs a licence filter dropped, and the
        #: capabilities that only a fetch would make routable. The
        #: :class:`~linguonnx.translate.Translator` fills both; the error
        #: messages name them.
        self.excluded_capabilities: Sequence[Tuple[Capability, str]] = ()
        self.uncached_capabilities: Sequence[Capability] = ()

        self._by_model: Dict[str, Capability] = {
            cap.model_id: cap for cap in self.capabilities}
        self.max_model_mb = self._check_max_model_mb(max_model_mb)
        #: Whether a pair no model under the cap covers may fall back to the
        #: smallest oversized model that does. See the module docstring.
        self._fallback_follows_cap = isinstance(oversize_fallback, _Unset)
        self.oversize_fallback = (isinstance(max_model_mb, _Unset)
                                  and MAX_MODEL_MB is None) \
            if self._fallback_follows_cap else bool(oversize_fallback)
        # The cached-is-free exemption is about a *download* budget. With a
        # fallback in play the cap is a load-latency budget instead, and on a
        # warm cache the exemption would waive it for every model there is.
        self.count_cached_as_free = (not self.oversize_fallback) \
            if isinstance(count_cached_as_free, _Unset) \
            else bool(count_cached_as_free)
        self._indexes: Dict[Tuple[Optional[int], bool], _Index] = {}
        self._index = self._index_for(self.max_model_mb,
                                      self.count_cached_as_free)
        # Every tag any runnable model names, cap or no cap. Used to resolve a
        # caller's tag onto a node, which must not change with the size budget:
        # `pt-BR` means `pt` whether or not `pt` is currently routable.
        self._addressable = self._index_for(None, True).languages

    @staticmethod
    def _check_max_model_mb(value: Union[int, None, "_Unset"]) -> Optional[int]:
        """Resolve the size cap, with the environment as the default.

        ``UNSET`` (the default) reads ``LINGUONNX_MAX_MODEL_MB``. When that
        is not set it is :data:`~linguonnx.limits.DEFAULT_MAX_MODEL_MB`, or
        the **download budget** when the budget is lower. Routing has to
        agree with what ``ensure_model_files`` will actually fetch: a model
        over ``LINGUONNX_MAX_DOWNLOAD_MB`` cannot be downloaded, so planning a
        route through it makes ``can_translate`` answer True for a pair that
        ``translate`` then refuses with ``DownloadTooLargeError``. The cached
        exemption lines up too - ``count_cached_as_free`` mirrors the download
        check running only when something is missing, and ``is_cached``
        itself accounts for a graph's derived ``external_data`` blobs, not
        only the registry-listed files, so this agreement holds even for an
        entry whose ``extra_files`` under-lists one (see
        ``model_manager._derived_blob_names``).

        An explicit ``None`` is "no cap" and overrules both, which is what a
        caller who passes it means.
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
        """The index a call runs against, after its per-call overrides."""
        cap = self.max_model_mb if isinstance(max_model_mb, _Unset) \
            else self._check_max_model_mb(max_model_mb)
        free = self.count_cached_as_free if count_cached_as_free is None \
            else count_cached_as_free
        return self._index_for(cap, free)

    # -- oversize fallback ------------------------------------------------

    @staticmethod
    def _fallback_ceiling() -> Optional[int]:
        """The highest cap the fallback may escalate to.

        The cold-download budget, read now rather than at import, so routing
        keeps agreeing with what ``ensure_model_files`` will actually fetch.
        Escalating past it would plan a route through a model the downloader
        then refuses with ``DownloadTooLargeError`` - a worse failure than the
        honest "no route", because it arrives later and names the wrong knob.
        """
        from linguonnx.model_manager import download_budget_mb

        return download_budget_mb()

    def _fallback_steps(self, index: _Index, src: Optional[str] = None,
                        tgt: Optional[str] = None,
                        max_hops: Optional[int] = None) -> List[int]:
        """Ascending caps to retry ``src -> tgt`` under, smallest first.

        Each step is the size of one oversized model, so raising the cap to it
        admits that model and every smaller one, and nothing else. Trying them
        in order is what makes "smallest sufficient fallback" true by
        construction rather than by a tie-break the cost model has to get
        right: NLLB (1866 MB) is searched, and wins, before MADLAD (4945 MB)
        is ever enumerated.

        Only models that touch ``src`` or ``tgt`` are considered, and at
        ``max_hops <= 2`` that loses nothing: a one-hop route is one model
        with both endpoints in it, and a two-hop route is ``src -> pivot``
        then ``pivot -> tgt``, so each of its two models still holds ``src``
        or ``tgt``. It stops being true at three hops, where the middle model
        of ``src -> p1 -> p2 -> tgt`` touches neither endpoint - so above two
        hops the filter is dropped and the whole graph's steps are used. That
        keeps ``route`` and :attr:`languages` answering for the same models,
        which is the invariant :class:`_Index` exists to hold, and it costs
        nothing on the common path: the filter is what takes an unroutable
        pair from a search per oversized size to two searches, and
        ``max_hops <= 2`` still gets it. Omit the pair to get the steps for
        the whole graph, which is what :attr:`languages` needs.

        A model already on disk is exempt from the download ceiling, because
        ``ensure_model_files`` only checks the download budget when a file is
        missing. Filtering it out here would refuse a route the downloader
        would have served, and the error would then advise prefetching a
        model that is already prefetched.

        That exemption is per model, but a step is a *size*, so it cannot
        carry the exemption with it: a step raised to a cached 4945 MB model
        also admits an uncached 1207 MB one that the budget forbids. The
        exemption is therefore re-applied per model when the escalated index
        is built - see the ``download_ceiling`` argument of
        :func:`_build_index` - and the steps here only decide *how far* the
        search may reach, never *who* it reaches.
        """
        cap = index.max_model_mb
        if cap is None:
            return []
        ceiling = self._fallback_ceiling()
        hops = self.max_hops if max_hops is None else max_hops
        endpoint_filter = (src is not None or tgt is not None) and hops <= 2
        sizes = set()
        for capability in index.oversized:
            # Every member of `index.oversized` already failed
            # `within_size_cap` against this same cap, so it is over it by
            # construction - the cached-is-free rule only ever *keeps* a
            # model, it never puts one here. No size re-check is needed.
            if endpoint_filter:
                ends = capability.endpoints()
                if src not in ends and tgt not in ends:
                    continue
            # Last, because `is_cached` stats the filesystem: the endpoint
            # filter above has already dropped most of the registry by then,
            # so a request pays the disk check for a handful of models rather
            # than for every oversized one.
            if ceiling is not None and capability.size_mb > ceiling \
                    and not capability.is_cached:
                continue
            sizes.add(capability.size_mb)
        return sorted(sizes)

    def _search(self, src: str, tgt: str, max_hops: int, prefer: str,
                short_circuit: bool, index: _Index,
                fallback: bool) -> Tuple[List[Route], Optional[int]]:
        """Enumerate under the cap, then above it only if that found nothing.

        Returns the routes and the cap that was waived to get them, ``None``
        when the cap was respected. The order is the whole point: the wider
        search is unreachable for any pair the capped one can serve, so an
        oversized model can never outrank a small model that already works.

        The escalation is bounded twice over. It is bounded *by construction*
        at one search per distinct oversized model size - 42 of them on the
        default registry under a 500 MB cap, and fewer once the pair's own
        endpoint filter applies - never more than the model count. It is
        bounded again, and much more tightly, by probing the **widest** step
        before scanning the ascending ones: the
        step indexes are nested, so a pair the widest cap cannot route is a
        pair no step can, and without the probe every unroutable pair pays a
        full two-hop search per step to arrive at the same empty list. That
        is the request-facing cost - a miss is what a server answers with 404
        - and it drops from N searches to two.
        """
        found = self._enumerate(src, tgt, max_hops, prefer, short_circuit,
                                index)
        if found or not fallback:
            return found, None
        return self._escalate(src, tgt, max_hops, prefer, short_circuit, index)

    def _escalate(self, src: str, tgt: str, max_hops: int, prefer: str,
                  short_circuit: bool, index: _Index, clean_only: bool = False
                  ) -> Tuple[List[Route], Optional[int]]:
        """The oversized half of :meth:`_search`, for a pair the cap cannot serve.

        ``clean_only`` is for a pair the cap serves only through flagged
        models: a step counts only if it adds a route with no flagged hop.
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
        """:meth:`_search` over the pair and its :meth:`_regional_fallbacks`,
        then over its :meth:`_default_region_fallbacks`.

        Every endpoint pair is tried within the cap before any is escalated,
        so `es-ES` under a 500 MB cap is served as `es` by a small model, not
        by the oversized model that serves `es-ES` itself. Escalated, the pair
        whose largest model is smallest wins, the exact pair on a tie, as the
        oversize fallback picks the smallest sufficient model for one pair.
        The default-region pairs are searched only when the first group has
        no route at all, so they never change a request that has one. ``bare``
        says which endpoints the caller sent with no subtag after the
        language: only those get a default region, so `es-MX`, routed as `es`,
        never becomes `es-ES`.

        A flagged model serves a pair only when nothing else does, and that
        includes a larger model the fallback may reach. Routes through flagged
        models under the cap are held back while the escalation looks for a
        clean one, and they answer only if it finds none.
        """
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

    def _fallback_on(self, oversize_fallback: Optional[bool],
                     max_model_mb: Union[int, None, "_Unset"] = UNSET) -> bool:
        """Whether a call may escalate, after its per-call overrides.

        A cap somebody set is a filter unless they also asked for the
        fallback, on a single call as much as on the constructor.
        """
        if oversize_fallback is not None:
            return bool(oversize_fallback)
        if self._fallback_follows_cap and not isinstance(max_model_mb, _Unset):
            return False
        return self.oversize_fallback

    # -- introspection ----------------------------------------------------

    @property
    def languages(self) -> FrozenSet[str]:
        """Every language a *runnable* model within the size cap can read or write.

        A language only an unrunnable or over-budget model reaches is not
        listed, because a caller reads this as "these are the languages I can
        ask for", and both filters apply to the models :meth:`route` will use.

        With ``oversize_fallback`` on, a language reachable *only* through an
        oversized model is listed, because :meth:`route` will now serve it.
        The cap still decides which model serves the pairs it can serve; it no
        longer decides which languages exist.
        """
        return self._languages_for(self._index, self.oversize_fallback)

    def languages_under(self, max_model_mb: Union[int, None, "_Unset"] = UNSET,
                        count_cached_as_free: Optional[bool] = None,
                        oversize_fallback: Optional[bool] = None
                        ) -> FrozenSet[str]:
        """:attr:`languages` for a size cap this graph was not built with.

        The per-call counterpart of the per-call ``max_model_mb=`` on
        :meth:`route`, so a caller who overrides the budget for one call can
        still ask what that budget covers.
        """
        index = self._resolve(max_model_mb, count_cached_as_free)
        return self._languages_for(
            index, self._fallback_on(oversize_fallback, max_model_mb))

    def _languages_for(self, index: _Index, fallback: bool) -> FrozenSet[str]:
        """The languages :meth:`route` can reach against ``index``.

        Answered from one index built at the escalation ceiling rather than by
        walking every step: the steps are nested, so their union is the widest
        of them, and this is read on the hot path by servers advertising a
        language list.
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
        """Runnable models the size cap left out. Named in :class:`NoRouteError`."""
        return self._index.oversized

    @staticmethod
    def _check_max_hops(max_hops: int) -> int:
        """The constructor's invariant, enforced on the per-call override too.

        ``max_hops=0`` used to run the direct-hop loop anyway and behave as
        ``max_hops=1``, which contradicted the constructor rejecting it.
        """
        if max_hops < 1:
            raise ValueError("max_hops must be at least 1")
        return max_hops

    def _node(self, tag: str) -> str:
        """Caller-supplied tag -> graph node. Strict about junk; see :func:`normalize_tag`."""
        try:
            node = normalize_tag(tag, strict=True)
        except MalformedTagError:
            # The lenient registry path can mint a node no standard knows, and
            # a node that exists must stay addressable by the name it has.
            # Only a tag that is neither parseable nor a node is refused.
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
        # `pt-BR` is well-formed and unsupported as written, but the graph is
        # keyed on the language subtag, and refusing a region the models simply
        # do not distinguish would be a worse answer than serving `pt`. A
        # script is what the reader must be able to read, so it never goes:
        # `zh-TW` is `zh-Hant`, and `az-Cyrl` is not `az`.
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
        """The region node of the same language that CLDR language matching
        rates closer to ``node`` than the bare language, or ``None``.

        `es-MX` is in Latin America, so it matches `es-419` better than `es`
        or `es-ES`. `es-GQ` matches `es` and `es-ES` equally, and keeps `es`.
        """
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

        A region node such as `es-ES` can be served only by a model the size
        cap excludes, or only as a target. The language without the region is
        then the better answer than no route, as it is for a region no model
        names (see :meth:`_node`). The target keeps its region first, because
        the region is a property of the output. A region whose default script
        differs from its language's (`az-RU` is Cyrillic, `az` Latin) is kept,
        and so is a script, variant or private-use subtag: `sr-Latn` as `sr`
        would change the script and `ext-PT-x-barranco` as `ext` the language.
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
        """Endpoint pairs to try when neither ``src -> tgt`` nor any of its
        :meth:`_regional_fallbacks` has a route.

        A bare language is tried at its default region, the region where it
        first appeared and is still spoken, as
        :func:`linguatag.with_default_region` gives it: `es` as `es-ES`. The
        region node must exist, and must keep the language and its default
        script: `yue` defaults to `yue-CN`, which is Simplified where `yue` is
        Traditional, so `yue` never routes as `yue-CN`. An endpoint the caller
        sent with a region (`bare_src` or `bare_tgt` false) keeps its node: a
        region the graph cut to the language is not a bare language. The order
        is the same as for :meth:`_regional_fallbacks`: source, target, then
        both.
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
        """Every model that can do this exact pair in one hop, best first."""
        index = index or self._index
        cands = list(index.bilingual.get((src, tgt), ()))
        cands += [c for c in index.multilingual if c.covers(src, tgt)]
        return sorted(cands, key=lambda c: self._cap_key(c, src, tgt))

    @staticmethod
    def _cap_key(cap: Capability, src: str, tgt: str) -> tuple:
        # Within one leg: unflagged first, then dedicated, then the named
        # specialist for this pair, then the more recently published upstream
        # model, then permissive, then small. `src`/`tgt` matter here (unlike
        # the other fields) because "specialist" is a claim about a specific
        # pair, not a property of the model in isolation.
        return (cap.flagged, 0 if cap.dedicated else 1,
                0 if is_specialist_for(cap.provenance_org, src, tgt) else 1,
                _recency_sort_value(cap.release_date),
                cap.tier_rank, cap.size_mb, cap.model_id)

    # -- pivots -----------------------------------------------------------

    def _pivot_candidates(self, src: str, tgt: str,
                          index: Optional[_Index] = None) -> List[str]:
        """Bounded, ordered pivot list. Never "every language in the graph".

        Order: pair-specific regional pivots, then the configured global
        preference, then any remaining language that is an endpoint of a
        dedicated edge. Languages reachable *only* through a multilingual model
        are excluded - pivoting through one of those uses the same model that
        already covers the direct pair, so it can never be an improvement.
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
        """Reorder an existing candidate list by ``src->pivot->tgt`` distance.

        The score is ``(max(leg, leg), sum(legs), table_index)``, worst leg
        first. Output through a pivot is bottlenecked by the **worse** of the
        two legs, so a candidate that is very close to the source cannot buy
        its way past a bad second leg: ranking on the sum alone would put
        ``gl`` ahead of ``en`` for ``es->ru``, because ``es->gl`` is tiny. The
        sum breaks ties as total path cost, and the table position breaks the
        rest, so the order stays stable.

        The candidate *set* is untouched - this only changes the order, so the
        search stays exactly as bounded as it was. A pivot that
        :mod:`orthography2ipa` does not know scores ``None``, which keeps its
        table position among the other unknowns and sorts it after every
        candidate that does have a distance. Unknown is not zero.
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
        dedicated = [c for c in index.bilingual.get((src, tgt), ())]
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

        # Under fewest_hops an unflagged direct route can never be beaten by a
        # longer one, so enumerating pivots would be pure waste on the hot path.
        if short_circuit and prefer == "fewest_hops" \
                and _has_clean_route(routes):
            return routes
        if max_hops < 2:
            return routes

        direct_multi = {c.model_id for c in index.multilingual
                        if c.covers(src, tgt)}
        pivots = self._pivot_candidates(src, tgt, index)

        rank_of = {lang: i for i, lang in enumerate(pivots)}
        for path in self._pivot_paths(pivots, max_hops - 1):
            nodes = (src,) + path + (tgt,)
            pivot_rank = tuple(rank_of[p] for p in path)
            legs = [self._legs(a, b, index) for a, b in zip(nodes, nodes[1:])]
            if any(not leg for leg in legs):
                continue
            for combo in itertools.product(*legs):
                ids = {c.model_id for c in combo}
                # Pivoting inside a single multilingual model that already does
                # the pair directly is strictly worse. Prune it.
                if len(ids) == 1 and ids & direct_multi:
                    continue
                hops = tuple(self._hop(cap, a, b)
                             for cap, a, b in zip(combo, nodes, nodes[1:]))
                routes.append(Route(src, tgt, hops, prefer=prefer,
                                    max_hops=max_hops, pivot_rank=pivot_rank,
                                    pivot_basis=self.pivot_ranking))
        return routes

    @staticmethod
    def _pivot_paths(pivots: Sequence[str], depth: int):
        """All ordered pivot tuples of length 1..depth, in preference order."""
        for n in range(1, depth + 1):
            for combo in itertools.permutations(pivots, n):
                yield combo

    # -- public API -------------------------------------------------------

    def routes(self, src: str, tgt: str, max_hops: Optional[int] = None,
               prefer: Optional[str] = None,
               limit: Optional[int] = None,
               max_model_mb: Union[int, None, "_Unset"] = UNSET,
               count_cached_as_free: Optional[bool] = None,
               oversize_fallback: Optional[bool] = None) -> List[Route]:
        """Every viable route, ranked best-first under the active policy.

        Bounded on purpose: returns at most ``limit`` routes (default
        ``max_routes``, 10). Each leg of a multi-hop route contributes at most
        its best dedicated and best multilingual candidate, so this is a
        curated ranking rather than an exhaustive product of every model
        combination. Returns ``[]`` rather than raising - use :meth:`route`
        when you want ``NoRouteError``.
        """
        bare = (_is_bare(src), _is_bare(tgt))
        src, tgt = self._node(src), self._node(tgt)
        prefer = prefer or self.prefer
        max_hops = self._check_max_hops(
            self.max_hops if max_hops is None else max_hops)
        limit = self.max_routes if limit is None else limit
        index = self._resolve(max_model_mb, count_cached_as_free)
        if src == tgt:
            return []
        fallback = self._fallback_on(oversize_fallback, max_model_mb)
        found, waived = self._search_endpoints(src, tgt, max_hops, prefer,
                                               short_circuit=False, index=index,
                                               fallback=fallback, bare=bare)
        if waived is not None:
            found = [replace(r, waived_size_cap=waived) for r in found]
        found.sort(key=lambda r: _route_key(r, prefer))
        # Dedupe identical hop chains that different pivot orders produced.
        out, seen = [], set()
        for route in found:
            sig = tuple((h.model_id, h.src, h.tgt) for h in route.hops)
            if sig in seen:
                continue
            seen.add(sig)
            out.append(route)
            if len(out) >= limit:
                break
        return out

    def route(self, src: str, tgt: str, max_hops: Optional[int] = None,
              prefer: Optional[str] = None,
              max_model_mb: Union[int, None, "_Unset"] = UNSET,
              count_cached_as_free: Optional[bool] = None,
              oversize_fallback: Optional[bool] = None) -> Route:
        """The single best route, or raise :class:`NoRouteError`.

        ``max_model_mb``, ``count_cached_as_free`` and ``oversize_fallback``
        override the graph's own size budget for this call, the way
        ``max_hops`` and ``prefer`` override the hop cap and the policy. Omit
        them to inherit; pass ``max_model_mb=None`` to lift the budget for one
        call.
        """
        raw_src, raw_tgt = src, tgt
        bare = (_is_bare(src), _is_bare(tgt))
        src, tgt = self._node(src), self._node(tgt)
        prefer = prefer or self.prefer
        max_hops = self._check_max_hops(
            self.max_hops if max_hops is None else max_hops)
        if src == tgt:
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
                f"{self._barred_hint(src, tgt)}")
        best = min(found, key=lambda r: _route_key(r, prefer))
        if waived is not None:
            best = replace(best, waived_size_cap=waived)
        return best

    def _why_not(self, src: str, tgt: str, max_hops: int, prefer: str,
                 index: _Index, fallback: bool = False) -> str:
        """Name the constraint that actually blocked the route.

        Two caps can each turn a servable pair into a failure, they are fixed
        in opposite directions, and they interact: a size budget removes the
        one multilingual model that covered a pair directly, and the chain that
        replaces it needs a hop the caller did not allow. "No route" alone
        sends that caller to the wrong knob, or to the wrong conclusion - that
        the language is unsupported.

        So each constraint is probed on its own, on the failure path only,
        where the search has already come back empty:

        * the **hop cap**, if one more hop finds a route under the same budget;
        * the **size cap**, if lifting the budget finds a route within the same
          hops.

        Both are reported when both are true, because both are. When neither
        is, the pair is genuinely uncovered and the licence and runnability
        hints say what covers it elsewhere.

        Raising ``max_hops`` on the caller's behalf is deliberately not done.
        Both caps were set by the same caller, and trading one for the other
        silently is not a decision this layer gets to make.

        The hop probe runs from ``max_hops=1`` only. The two-hop search is the
        expensive one, and speculating a third hop on every miss would make
        failure cost more than success.
        """
        hint = ""
        if max_hops == 1:
            hint += " (max_hops=1: only direct models were considered)"
            if self._enumerate(src, tgt, 2, prefer, short_circuit=True,
                               index=index):
                hint += "; a 2-hop route exists, so raise max_hops to use it"
        if fallback:
            # `max_model_mb` did not block this pair - the fallback already
            # waived it and still found nothing, so naming it sends the
            # operator to a knob that is switched off for exactly this case.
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

        Only reachable with ``oversize_fallback`` on. There the size cap is a
        preference and was already waived for this pair, so the model that
        would serve it was not kept out by ``max_model_mb`` at all - it was
        kept out by ``LINGUONNX_MAX_DOWNLOAD_MB``, which
        :meth:`_fallback_steps` refuses to escalate past so that routing keeps
        agreeing with ``ensure_model_files``.

        Saying "raise max_model_mb" here is worse than saying nothing. Raising
        it does make the route appear, because an explicit cap is not clamped
        to the download budget - and then ``translate()`` fetches the model
        and fails with ``DownloadTooLargeError``. The advice would walk the
        operator from a clear failure into a confusing one.

        A model already on disk is never named here, because
        ``ensure_model_files`` checks the download budget only when a file is
        missing: a cached model is not blocked by the budget, so
        :meth:`_fallback_steps` keeps it and this hint has nothing to say
        about it. That is what makes "prefetch the model" true advice - the
        models this message names are exactly the ones prefetching would
        unblock.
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
        """Whether an excluded model is on a route that lifting the cap allows.

        A model that covers the pair outright always qualifies; so does one
        that serves a leg of a route the uncapped search found. Listing every
        oversized model instead would name models that had nothing to do with
        this pair.
        """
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

    def _excluded_hint(self, src: str, tgt: str) -> str:
        """Say so when the only thing blocking a route is a selection filter.

        Non-commercial models are left out of the default graph so nobody
        inherits CC-BY-NC output without asking for it. That is the right
        default, but silence is the wrong way to enforce it: a language only
        NLLB covers (Kabuverdianu, for one) would otherwise look simply
        unsupported. Name the models and the filter that dropped them.
        """
        covering: Dict[str, List[str]] = {}
        for cap, hint in self.excluded_capabilities:
            if cap.covers(src, tgt):
                covering.setdefault(hint, []).append(cap.model_id)
        return "".join(f" -- {hint.format(', '.join(sorted(ids)))}"
                       for hint, ids in sorted(covering.items()))

    def _uncached_hint(self, src: str, tgt: str) -> str:
        """Say when the only thing blocking a route is that nothing is cached.

        With ``fetch_on_demand=False`` an absent model is not routable, so a
        pair only an absent model covers comes back as "no route". That is a
        *constraint the operator set*, not a gap in the registry, and the two
        must never read the same: the operator's fix is a prefetch, and the
        message has to say which model to prefetch for that to be actionable.
        """
        covering = sorted({f"{cap.model_id} ({cap.size_mb} MB)"
                           for cap in self.uncached_capabilities if cap.covers(src, tgt)})
        if not covering:
            return ""
        return (f" -- model(s) cover this pair but are not cached and "
                f"fetch_on_demand is off: {', '.join(covering)}; prefetch "
                f"them (linguonnx.model_manager.prefetch) or pass "
                f"fetch_on_demand=True to download on the request path")

    def _unrunnable_hint(self, src: str, tgt: str) -> str:
        """Say when the pair is covered, but only by a model nothing can run.

        Without this the caller reads "no route" as "this language pair is not
        in the registry", which is the wrong thing to go and fix.
        """
        covering = sorted({cap.model_id for cap in self.unrunnable_capabilities
                           if cap.covers(src, tgt)})
        if not covering:
            return ""
        reasons = sorted({cap.unrunnable_because
                          for cap in self.unrunnable_capabilities
                          if cap.covers(src, tgt)})
        return (f" -- model(s) cover this pair but cannot be run: "
                f"{', '.join(covering)} ({'; '.join(reasons)})")

    def can_translate(self, src: str, tgt: str, max_hops: Optional[int] = None,
                      max_model_mb: Union[int, None, "_Unset"] = UNSET,
                      count_cached_as_free: Optional[bool] = None,
                      oversize_fallback: Optional[bool] = None) -> bool:
        """Whether :meth:`route` would succeed *and* the route would execute.

        Answers for the same models ``translate()`` will use: a pair served
        only by a model this library cannot run is ``False``, not ``True``
        followed by ``NotImplementedError`` two calls later.
        """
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
        """Check a :class:`Route` built outside the graph before it is executed.

        ``translate(route=...)`` is the escape hatch for a caller who disagrees
        with the cost model, and it runs the hops verbatim. Nothing in a
        hand-built :class:`Hop` is checked by construction, and the failure it
        invites is the one this whole module exists to prevent: a directional
        model - IndicTrans2 ``en-indic``, the one-way ``nos-coda`` pairs,
        liv4ever - accepts both tags of a backwards hop, because both are in
        its code map, and translates in the direction it was trained in while
        the caller is told it got the other one.

        Raises :class:`InvalidRouteError`; returns the route so it can be used
        inline.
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
