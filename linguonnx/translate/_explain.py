"""The text that says why :class:`NoRouteError` has no route."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

from linguatag import language_scope, parent

from linguonnx.model_manager import list_models
from linguonnx.translate._capability import missing_extra_packages
from linguonnx.translate._tags import hint_pairs

if TYPE_CHECKING:
    from linguonnx.translate.graph import Capability, _Index

#: Languages that no model names, with the graph languages of the same small
#: group. The no-route message names them; nothing routes to them. `raj` is
#: the ISO 639-2 code of Rajasthani, and Glottolog puts Marwari in its
#: Rajasthani clade (raja1256). The linguatag tree is too uneven to derive
#: these rows: many of its clades are whole families.
RELATED_LANGUAGES: Dict[str, Tuple[str, ...]] = {"mwr": ("raj",)}


class _ExplainMixin:
    """Hint methods of :class:`~linguonnx.translate.graph.TranslationGraph`."""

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

    def _missing_converter_hint(self, variety: str) -> str:
        """Name the converter into ``variety`` that only a missing extra keeps
        out of the route."""
        language = variety.split("-")[0]
        caps = [cap for cap in self.unrunnable_capabilities
                if cap.arch == "rules" and cap.pair == (language, variety)]
        if not caps:
            return ""
        entries = list_models(kind="translate")
        for cap in caps:
            entry = entries.get(cap.model_id, {})
            if (entry.get("extra")
                    and missing_extra_packages(entry["extra"])):
                return (f"install linguonnx[{entry['extra']}] to add the "
                        f"{cap.model_id} converter to {variety}")
        return ""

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
        pairs = hint_pairs(src, tgt)
        covering: Dict[str, List[str]] = {}
        for cap, hint in self.excluded_capabilities:
            if any(cap.covers(*pair) for pair in pairs):
                covering.setdefault(hint, []).append(cap.model_id)
        return "".join(f" -- {hint.format(', '.join(sorted(ids)))}"
                       for hint, ids in sorted(covering.items()))

    def _uncached_hint(self, src: str, tgt: str) -> str:
        """Say so when only an uncached model covers the pair and ``fetch_on_demand`` is off."""
        pairs = hint_pairs(src, tgt)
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
        pairs = hint_pairs(src, tgt)
        blocked = [cap for cap in self.unrunnable_capabilities
                   if any(cap.covers(*pair) for pair in pairs)]
        if not blocked:
            return ""
        covering = sorted({cap.model_id for cap in blocked})
        reasons = sorted({cap.unrunnable_because for cap in blocked})
        return (f" -- model(s) cover this pair but cannot be run: "
                f"{', '.join(covering)} ({'; '.join(reasons)})")
