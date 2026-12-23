"""Which models can run here, and which org is a language's specialist.

Re-exported by :mod:`linguonnx.translate.graph`.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import re
from datetime import date
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

LOG = logging.getLogger("linguonnx.translate.graph")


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
        for step in [entry] + entry.get("then", []):
            module = step["callable"].partition(":")[0]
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
