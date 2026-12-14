"""Offline translation on ONNX Runtime.

```python
from linguonnx import load_translator

tx = load_translator()
tx.translate("bom dia", src="pt", tgt="eu")            # -> str
tx.translate("bom dia", src="pt", tgt="eu", return_route=True)   # -> (str, Route)
tx.route("pt", "eu")                                   # inspect, translate nothing
tx.routes("pt", "eu")                                  # every viable route, ranked
tx.available_languages                                 # union over the graph
```

Routing is explained in :mod:`linguonnx.translate.graph`, the decode loop in
:mod:`linguonnx.translate.decode`. Nothing here imports torch.
"""

from __future__ import annotations

import logging
import threading
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from typing import (Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple,
                    Union)

from linguatag import default_member, maximize

from linguonnx.limits import operator_budget_is_set
from linguonnx import model_manager
from linguonnx.model_manager import list_models
from linguonnx.providers import ProviderSpec
from linguonnx.translate.decode import GenerationConfig
from linguonnx.translate.graph import (DEFAULT_PIVOT_PREFERENCE, UNSET,
                                       Capability, Hop, NoRouteError, Route,
                                       TranslationGraph, _Unset, normalize_tag)
from linguonnx.translate.models import TranslationModel, capability_from_entry
from linguonnx.translate.quality import (flagged_target_languages,
                                         is_language_flagged,
                                         is_quality_flagged,
                                         language_flag_reason_for,
                                         quality_flag_reasons_for)

LOG = logging.getLogger(__name__)

__all__ = ["Translator", "load_translator", "Route", "Hop", "NoRouteError",
           "GenerationConfig", "is_quality_flagged", "quality_flag_reasons_for",
           "is_language_flagged", "language_flag_reason_for"]

#: Loaded models a Translator keeps. Four keeps a two-hop route and its
#: neighbours warm within a few GB; the whole default graph is ~25 GB.
DEFAULT_MODEL_CACHE_SIZE = 4

#: Size budget of the loaded-model cache, in MB, or ``None``. It bounds what
#: the cache keeps, not peak RSS: see ``docs/models.md``.
DEFAULT_MAX_LOADED_MB = None

#: Translations that run at once, or ``None``. The one bound on peak RSS.
DEFAULT_MAX_CONCURRENT_TRANSLATIONS = None


#: The hint for a model a caller's `models=` list left out. ``{}`` takes the ids.
_NOT_NAMED = ("model(s) not named in models= cover this pair: {}; "
              "add them to use them")


def _left_out(registry: Dict[str, dict], precision: Optional[str],
              include_noncommercial: bool, exclude_flagged: bool = False,
              min_chrf: Optional[float] = None) -> Dict[str, str]:
    """``model_id -> hint`` for each model the selection filters drop.

    Each hint names the filter and the way out. ``{}`` takes the model ids.
    """
    reasons = {}
    for model_id, entry in registry.items():
        quality = entry.get("quality") or {}
        chrf = quality.get("chrf_vs_ref")
        if not include_noncommercial and entry["license_tier"] == "non-commercial":
            reasons[model_id] = ("excluded non-commercial model(s) cover this "
                                 "pair: {}; pass include_noncommercial=True "
                                 "to use them")
        # A rule-based entry has no weights and so no precision; the filter
        # does not apply to it.
        elif precision and entry.get("precision") not in (None, precision):
            reasons[model_id] = (f"model(s) left out by precision={precision!r} "
                                 "cover this pair: {}; pass precision=None to "
                                 "use them")
        elif exclude_flagged and is_quality_flagged(model_id, registry):
            reasons[model_id] = ("flagged model(s) cover this pair: {}; pass "
                                 "exclude_flagged=False to use them")
        # An unmeasured model is never cut by the floor.
        elif min_chrf is not None and chrf is not None and chrf < min_chrf:
            reasons[model_id] = (f"model(s) below min_chrf={min_chrf} cover "
                                 "this pair: {}; lower min_chrf to use them")
    return reasons


def _select_entries(precision: Optional[str], include_noncommercial: bool,
                    models: Optional[Sequence[str]],
                    exclude_flagged: bool = False,
                    min_chrf: Optional[float] = None) -> Dict[str, dict]:
    registry = list_models(kind="translate")
    if models is not None:
        missing = [m for m in models if m not in registry]
        if missing:
            raise ValueError(f"unknown translation model(s): {', '.join(missing)}")
        return {m: registry[m] for m in models}
    left_out = _left_out(registry, precision, include_noncommercial,
                         exclude_flagged, min_chrf)
    return {m: entry for m, entry in registry.items() if m not in left_out}


class Translator:
    """A routing graph plus the models it can route through.

    Models are downloaded and their ONNX sessions built **lazily**, on the
    first hop that actually needs them, so building a Translator over the whole
    registry costs nothing but JSON parsing.
    """

    def __init__(self, entries: Dict[str, dict],
                 prefer: str = "fewest_hops", max_hops: int = 2,
                 pivot_preference: Sequence[str] = DEFAULT_PIVOT_PREFERENCE,
                 max_routes: int = 10,
                 pivot_ranking: str = "auto",
                 max_model_mb: Union[int, None, _Unset] = UNSET,
                 count_cached_as_free: Union[bool, _Unset] = UNSET,
                 oversize_fallback: Union[bool, _Unset] = UNSET,
                 num_beams: Optional[int] = None,
                 max_new_tokens: Optional[int] = None,
                 length_penalty: Optional[float] = None,
                 no_repeat_ngram_size: Optional[int] = None,
                 generation: Optional[GenerationConfig] = None,
                 model_cache_size: int = DEFAULT_MODEL_CACHE_SIZE,
                 max_loaded_mb: Optional[int] = DEFAULT_MAX_LOADED_MB,
                 max_concurrent_translations: Optional[int] =
                 DEFAULT_MAX_CONCURRENT_TRANSLATIONS,
                 enforce_download_budget: bool = True,
                 fetch_on_demand: bool = True,
                 providers: Optional[Sequence[ProviderSpec]] = None,
                 threads: Optional[int] = None,
                 left_out: Optional[Dict[str, str]] = None):
        # With fetch_on_demand off, uncached models are kept apart so that a
        # miss can name what to prefetch.
        self.fetch_on_demand = bool(fetch_on_demand)
        absent: Dict[str, dict] = {}
        if not self.fetch_on_demand:
            cached: Dict[str, dict] = {}
            for model_id, entry in entries.items():
                target = cached if model_manager.is_cached(
                    model_id, kind="translate") else absent
                target[model_id] = entry
            # An entry with no graphs downloads nothing, so it is always
            # "cached". It cannot stand in for a cache that holds no model.
            if not any(entry.get("graphs") for entry in cached.values()):
                raise ValueError(
                    "fetch_on_demand=False and none of the "
                    f"{len(absent)} selected translation model(s) are cached; "
                    "prefetch at least one (linguonnx.model_manager.prefetch) "
                    "or pass fetch_on_demand=True")
            entries = cached
        self._entries = entries
        self._providers = providers
        self._threads = threads
        # Waived together with the routing cap, so that a routed hop can download.
        self._enforce_download_budget = enforce_download_budget
        registry = list_models(kind="translate")
        self.graph = TranslationGraph(
            [capability_from_entry(e, registry) for e in entries.values()],
            pivot_preference=pivot_preference, prefer=prefer,
            max_hops=max_hops, max_routes=max_routes,
            pivot_ranking=pivot_ranking, max_model_mb=max_model_mb,
            count_cached_as_free=count_cached_as_free,
            oversize_fallback=oversize_fallback)
        if pivot_ranking == "auto" and self.graph.pivot_ranking != "phonological":
            LOG.debug("pivot_ranking='auto' fell back to %r: orthography2ipa "
                      "is not installed (pip install linguonnx[distance])",
                      self.graph.pivot_ranking)
        # Models a selection filter dropped, each with the hint that names
        # the filter, for the no-route message.
        chosen = set(entries)
        left_out = left_out or {}
        self.graph.excluded_capabilities = [
            (capability_from_entry(e, registry),
             left_out.get(model_id, _NOT_NAMED))
            for model_id, e in registry.items()
            if model_id not in chosen and model_id not in absent
        ] if entries else []
        self.graph.uncached_capabilities = [capability_from_entry(e, registry)
                                            for e in absent.values()]
        decode = {name: value for name, value in (
            ("num_beams", num_beams), ("max_new_tokens", max_new_tokens),
            ("length_penalty", length_penalty),
            ("no_repeat_ngram_size", no_repeat_ngram_size))
            if value is not None}
        if generation is not None and decode:
            raise TypeError("pass the decode settings in generation=, not "
                            "also as " + ", ".join(sorted(decode)))
        self.generation = generation or GenerationConfig(**decode)
        if model_cache_size < 1:
            raise ValueError("model_cache_size must be at least 1")
        self._cache_size = model_cache_size
        if max_loaded_mb is not None and max_loaded_mb < 1:
            raise ValueError("max_loaded_mb must be at least 1, or None")
        self._max_loaded_mb = max_loaded_mb
        if max_concurrent_translations is not None \
                and max_concurrent_translations < 1:
            raise ValueError(
                "max_concurrent_translations must be at least 1, or None")
        self._max_concurrent = max_concurrent_translations
        # An in-flight model is held by its thread, not by the cache, so only
        # this bounds how many models are resident.
        self._slots = (threading.Semaphore(max_concurrent_translations)
                       if max_concurrent_translations is not None else None)
        self._loaded: "OrderedDict[str, TranslationModel]" = OrderedDict()
        #: ``(requested_tgt, tgt)`` pairs already warned about.
        self._dropped_regions_warned: Set[Tuple[str, str]] = set()
        # `_cache_lock` guards the cache bookkeeping only. The per-model locks
        # in `_load_locks` give every thread the same `TranslationModel`, and
        # that object's own lock covers the download and the session builds.
        self._cache_lock = threading.Lock()
        self._load_locks: Dict[str, threading.Lock] = {}

    # -- introspection ----------------------------------------------------

    @property
    def available_languages(self) -> frozenset:
        """Every BCP-47 tag reachable as a source or a target, over all models."""
        return self.graph.languages

    def quality_flag_reasons(self, model_id: str) -> Tuple[str, ...]:
        """Why ``model_id`` is quality-flagged, or ``()``. Reads the full
        registry, so a filtered-out precision twin still counts."""
        return quality_flag_reasons_for(model_id)

    def language_flag_reason(self, model_id: str, lang: str,
                             side: str = "target") -> Optional[str]:
        """Why ``model_id`` must not be used for ``lang``, or ``None``. Reads
        the full registry, as :meth:`quality_flag_reasons` does."""
        return language_flag_reason_for(model_id, lang, side)

    @property
    def flagged_languages(self) -> Dict[str, Tuple[str, ...]]:
        """``lang -> reasons`` for languages this translator cannot *write*.

        A language is listed only when every selected model that covers it as
        a target is flagged for it, so a flag on one of two providers costs
        nothing. See :func:`~linguonnx.translate.quality.flagged_target_languages`.
        """
        return flagged_target_languages(self._entries,
                                        list_models(kind="translate"))

    @property
    def unflagged_languages(self) -> frozenset:
        """:attr:`available_languages` minus :attr:`flagged_languages`.

        The coverage to quote: a model can claim a language it does not write.
        A source-only language stays.
        """
        return self.available_languages - frozenset(self.flagged_languages)

    @property
    def models(self) -> Dict[str, dict]:
        """The registry entries this translator routes over."""
        return dict(self._entries)

    @property
    def prefer(self) -> str:
        return self.graph.prefer

    @property
    def max_hops(self) -> int:
        return self.graph.max_hops

    @property
    def max_model_mb(self) -> Optional[int]:
        """The per-model size budget in force, or ``None`` for no budget."""
        return self.graph.max_model_mb

    @property
    def count_cached_as_free(self) -> bool:
        """Whether a model already on disk is exempt from :attr:`max_model_mb`."""
        return self.graph.count_cached_as_free

    @property
    def oversize_fallback(self) -> bool:
        """Whether a pair no model under :attr:`max_model_mb` covers may fall
        back to the smallest oversized model that does."""
        return self.graph.oversize_fallback

    @property
    def pivot_ranking(self) -> str:
        """The pivot ranking in force, ``"phonological"`` or ``"table"``."""
        return self.graph.pivot_ranking

    def route(self, src: str, tgt: str, max_hops: Optional[int] = None,
              prefer: Optional[str] = None,
              max_model_mb: Union[int, None, _Unset] = UNSET,
              count_cached_as_free: Optional[bool] = None,
              oversize_fallback: Optional[bool] = None) -> Route:
        """The best route, without translating. Raises :class:`NoRouteError`."""
        return self.graph.route(src, tgt, max_hops=max_hops, prefer=prefer,
                                max_model_mb=max_model_mb,
                                count_cached_as_free=count_cached_as_free,
                                oversize_fallback=oversize_fallback)

    def routes(self, src: str, tgt: str, max_hops: Optional[int] = None,
               prefer: Optional[str] = None,
               limit: Optional[int] = None,
               max_model_mb: Union[int, None, _Unset] = UNSET,
               count_cached_as_free: Optional[bool] = None,
               oversize_fallback: Optional[bool] = None) -> List[Route]:
        """Every viable route, ranked best-first. Bounded; see the graph docstring."""
        return self.graph.routes(src, tgt, max_hops=max_hops, prefer=prefer,
                                 limit=limit, max_model_mb=max_model_mb,
                                 count_cached_as_free=count_cached_as_free,
                                 oversize_fallback=oversize_fallback)

    def can_translate(self, src: str, tgt: str,
                      max_hops: Optional[int] = None,
                      max_model_mb: Union[int, None, _Unset] = UNSET,
                      count_cached_as_free: Optional[bool] = None,
                      oversize_fallback: Optional[bool] = None) -> bool:
        return self.graph.can_translate(
            src, tgt, max_hops=max_hops, max_model_mb=max_model_mb,
            count_cached_as_free=count_cached_as_free,
            oversize_fallback=oversize_fallback)

    # -- models -----------------------------------------------------------

    @property
    def loaded_models(self) -> List[str]:
        """Ids currently holding ONNX sessions, least recently used first."""
        with self._cache_lock:
            return list(self._loaded)

    @property
    def max_loaded_mb(self) -> Optional[int]:
        """The cache's byte budget in MB, or ``None`` for no budget."""
        return self._max_loaded_mb

    @property
    def max_concurrent_translations(self) -> Optional[int]:
        """How many translations may run at once, or ``None`` for no limit."""
        return self._max_concurrent

    @property
    def loaded_mb(self) -> int:
        """Declared MB the cache currently retains, over :attr:`loaded_models`.

        This is the registry's ``size_mb``, **not** measured RSS, and that is
        deliberate. The ONNX sessions are memory-mapped, so a session's RSS
        depends on which pages the last request happened to touch: it climbs
        as a model is used and does not fall when it stops being used. You
        cannot evict against a number that moves under you, and two hosts
        running the same route would read different numbers. ``size_mb``
        already drives routing (``max_model_mb``), it is stable, and it is
        known *before* the model is loaded - which is what a budget needs.

        It is a proxy, and an underestimate. Peak RSS is larger than the
        declared size, and the ratio is higher for a small model: a fixed
        per-process cost - ONNX Runtime and its arenas - dominates a small
        model and is noise for a large one.

        This counts what the **cache retains**, which is bounded by
        ``max_loaded_mb`` at all times. It is not process RSS and does not
        try to be: a model being translated through by a thread that already
        took it out of the cache is resident and is not counted here, because
        the cache neither owns it nor can free it. Bound that term with
        ``max_concurrent_translations``; see ``docs/models.md``.
        """
        with self._cache_lock:
            return self._loaded_mb_locked()

    def _touch(self, model_id: str) -> Optional[TranslationModel]:
        """The cached model, moved to the most-recent end. None if not cached."""
        with self._cache_lock:
            model = self._loaded.get(model_id)
            if model is not None:
                self._loaded.move_to_end(model_id)
            return model

    def _size_mb(self, model_id: str) -> int:
        """The registry's declared size for ``model_id``, in MB."""
        entry = self._entries.get(model_id)
        return int(entry["size_mb"]) if entry else 0

    def _loaded_mb_locked(self) -> int:
        return sum(self._size_mb(model_id) for model_id in self._loaded)

    def _evict_down_to_size(self) -> None:
        """Drop least-recently-used entries until both budgets are met.

        Eviction removes the dict entry and nothing else. It deliberately
        does **not** clear the evicted model's ``_decoder``/``_tokenizer``.
        Clearing them is a no-op when the cache held the last reference -
        dropping the entry already frees the sessions - and it is a bug when
        it did not: a thread decoding through that model still holds it, and
        the next attribute access rebuilds three InferenceSessions on an
        object no longer in ``_loaded``. Those bytes are then resident,
        uncounted and unevictable for the life of the object.

        Leaving the object alone makes eviction mean "the cache stops
        retaining this". The sessions die with the last reference, which is
        the last thread using them, which is exactly when they may die.
        """
        while len(self._loaded) > self._cache_size:
            model_id, _ = self._loaded.popitem(last=False)
            LOG.debug("evicting %s from the model cache (limit %d)",
                      model_id, self._cache_size)
        if self._max_loaded_mb is None:
            return
        # Same LRU order as the count budget. One model always stays, so a
        # model over the whole budget still loads.
        while len(self._loaded) > 1 and \
                self._loaded_mb_locked() > self._max_loaded_mb:
            model_id, _ = self._loaded.popitem(last=False)
            LOG.debug("evicting %s from the model cache (%d MB budget)",
                      model_id, self._max_loaded_mb)
        resident = self._loaded_mb_locked()
        if resident > self._max_loaded_mb:
            LOG.warning(
                "model cache holds %s at %d MB, over the %d MB max_loaded_mb "
                "budget; loading it anyway rather than refusing the language",
                next(iter(self._loaded)), resident, self._max_loaded_mb)

    @contextmanager
    def _translation_slot(self) -> Iterator[None]:
        """Hold one of ``max_concurrent_translations`` slots, or nothing.

        Callers over the limit block here rather than loading another model.
        Blocking is the point: this is what turns "peak RSS grows with
        whatever the web server's threadpool admits" into a number an
        operator chose.
        """
        if self._slots is None:
            yield
            return
        self._slots.acquire()
        try:
            yield
        finally:
            self._slots.release()

    def _reject_unselected(self, model_id: str) -> None:
        """Refuse a model this translator did not select, and say why.

        The routing graph can only report such a model as unknown, because it
        never saw it. This layer knows the difference between "no such model"
        and "filtered out", and naming the flag is the difference between a
        caller fixing their call and a caller assuming the model is missing.
        """
        raise ValueError(
            f"{model_id!r} is not in this translator's models. "
            f"It is filtered out (see include_noncommercial=, precision= "
            f"and models= on load_translator) or it does not exist.")

    def model(self, model_id: str) -> TranslationModel:
        """The loaded model for ``model_id``, building it on first use.

        Only ids inside this translator's own selection are loadable. Falling
        back to the full registry here would let a caller-supplied ``route=``
        translate through a model the licence filter excluded, which is exactly
        what ``include_noncommercial=False`` promises will not happen.
        """
        cached = self._touch(model_id)
        if cached is not None:
            return cached

        entry = self._entries.get(model_id)
        if entry is None:
            self._reject_unselected(model_id)

        # One lock per model id, so all threads get one object. The object
        # builds lazily under its own lock; two objects would mean two sets of
        # sessions.
        with self._cache_lock:
            lock = self._load_locks.setdefault(model_id, threading.Lock())
        with lock:
            # Re-check: another thread may have finished the load while this
            # one waited on the lock.
            cached = self._touch(model_id)
            if cached is not None:
                return cached
            LOG.info("loading translation model %s (%s, %s MB)", model_id,
                     entry["arch"], entry["size_mb"])
            model = TranslationModel(
                model_id, entry,
                enforce_download_budget=self._enforce_download_budget,
                providers=self._providers, threads=self._threads)
            with self._cache_lock:
                self._loaded[model_id] = model
                self._loaded.move_to_end(model_id)
                self._evict_down_to_size()
            return model

    # -- translation ------------------------------------------------------

    def translate(self, text: str, src: Optional[str] = None,
                  tgt: Optional[str] = None, *,
                  route: Optional[Route] = None,
                  model: Optional[str] = None,
                  return_route: bool = False,
                  max_hops: Optional[int] = None,
                  prefer: Optional[str] = None,
                  max_model_mb: Union[int, None, _Unset] = UNSET,
                  count_cached_as_free: Optional[bool] = None,
                  oversize_fallback: Optional[bool] = None,
                  num_beams: Optional[int] = None,
                  max_new_tokens: Optional[int] = None,
                  target_token: Optional[str] = None
                  ) -> Union[str, Tuple[str, Route]]:
        """Translate ``text``.

        Three ways to say *how*, in order of precedence:

        ``model=``
            Pin one registry model and bypass routing entirely.
        ``route=``
            Execute a caller-supplied :class:`Route` verbatim, even when it is
            not the top-ranked one. This is the escape hatch for a caller who
            disagrees with the cost model.
        ``src=``/``tgt=``
            The normal path: score the candidate routes and take the winner.

        ``return_route=True`` returns ``(text, route)`` so a multi-hop
        translation is never silent.
        """
        config = self.generation
        if num_beams is not None or max_new_tokens is not None:
            config = GenerationConfig(
                max_new_tokens=max_new_tokens if max_new_tokens is not None
                else config.max_new_tokens,
                num_beams=num_beams if num_beams is not None else config.num_beams,
                length_penalty=config.length_penalty,
                no_repeat_ngram_size=config.no_repeat_ngram_size,
                early_stopping=config.early_stopping)

        # Before routing, because `model=` loads the model to route. One slot
        # per translation: a slot per hop deadlocks a two-hop route at 1.
        with self._translation_slot():
            return self._translate_locked(
                text, src, tgt, route=route, model=model,
                return_route=return_route, max_hops=max_hops, prefer=prefer,
                max_model_mb=max_model_mb,
                count_cached_as_free=count_cached_as_free,
                oversize_fallback=oversize_fallback, config=config,
                target_token=target_token)

    def _translate_locked(self, text, src, tgt, *, route, model, return_route,
                          max_hops, prefer, max_model_mb,
                          count_cached_as_free, oversize_fallback, config,
                          target_token):
        """Route and run, with this translation's slot already held."""
        if model is not None:
            chosen = self._pinned_route(model, src, tgt)
        elif route is not None:
            # A backwards hop through a one-directional model translates the
            # wrong way without an error. Selection is checked first, because
            # only this layer can name the filter that dropped a model.
            for hop in route.hops:
                if hop.model_id not in self._entries:
                    self._reject_unselected(hop.model_id)
            chosen = self.graph.validate_route(route)
        else:
            if src is None or tgt is None:
                raise ValueError("give src= and tgt=, or a route=, or a model=")
            chosen = self.route(src, tgt, max_hops=max_hops, prefer=prefer,
                                max_model_mb=max_model_mb,
                                count_cached_as_free=count_cached_as_free,
                                oversize_fallback=oversize_fallback)
            dropped = (chosen.requested_tgt, chosen.tgt)
            if chosen.requested_tgt and dropped not in self._dropped_regions_warned:
                self._dropped_regions_warned.add(dropped)
                # Without a hint no model writes the region: nothing to act on.
                if chosen.regional_hint:
                    LOG.warning("%r is translated as %r: %s", *dropped,
                                chosen.regional_hint)
                else:
                    LOG.debug("%r is translated as %r", *dropped)

        LOG.info("translating %s -> %s via %s", chosen.src, chosen.tgt,
                 " | ".join(f"{hop.model_id}:{hop.src}->{hop.tgt}"
                            for hop in chosen.hops))

        out = text
        last = chosen.hops[-1]
        for hop in chosen.hops:
            token = target_token
            if (token is None and hop is last and tgt is not None
                    and route is None):
                token = self.target_token(hop.model_id, tgt)
            out = self.model(hop.model_id).translate(
                out, hop.src, hop.tgt, config=config, target_token=token)
        return (out, chosen) if return_route else out

    def target_token(self, model_id: str, tgt: str) -> Optional[str]:
        """The ``>>xxx<<`` token ``model_id`` needs to write ``tgt``.

        A model can carry a token for one region of its target language
        (``regional_target_tokens``, e.g. ``pt-BR`` -> ``>>pob<<``). A group
        model builds the token from its ``native_codes`` row for the region.
        Any other tag of that language gets the entry's single
        ``target_token``, or ``None`` when the entry has none.
        """
        entry = self._entries[model_id]
        region = normalize_tag(tgt).split("-x-")[0]
        token = entry.get("regional_target_tokens", {}).get(region)
        if token:
            return token
        template = entry.get("target_token_template")
        if template:
            language, _, subtag = region.partition("-")
            candidates = [region]
            # A region that is the language's own (`nn-NO`) is the bare
            # language. `pt-PT` and `es-CO` are other varieties: no token.
            if subtag and str(maximize(language)).endswith("-" + subtag):
                candidates.append(language)
            candidates.append(default_member(candidates[-1]))
            for candidate in candidates:
                if candidate in entry["native_codes"]:
                    return template.format(code=entry["native_codes"][candidate])
        return entry.get("target_token")

    def _pinned_route(self, model_id: str, src: Optional[str],
                      tgt: Optional[str]) -> Route:
        """A one-hop Route through a named model, with no scoring at all."""
        loaded = self.model(model_id)
        capability = loaded.capability
        if capability.pair is not None:
            hop_src, hop_tgt = capability.pair
        else:
            if src is None or tgt is None:
                raise ValueError(
                    f"{model_id} is multilingual; src= and tgt= are required")
            hop_src, hop_tgt = normalize_tag(src), normalize_tag(tgt)
            # `pt-BR` is a token of a group model (`native_codes`), not a
            # node: the hop targets `pt` and `target_token` selects the region.
            language = hop_tgt.split("-")[0]
            if hop_src != hop_tgt \
                    and not capability.covers(hop_src, hop_tgt) \
                    and loaded.entry.get("target_token_template") \
                    and hop_tgt in loaded.entry["native_codes"] \
                    and capability.covers(hop_src, language):
                hop_tgt = language
            if not capability.covers(hop_src, hop_tgt):
                flag = (capability.barred_targets.get(hop_tgt)
                        or capability.barred_sources.get(hop_src))
                raise NoRouteError(
                    f"{model_id} does not cover {hop_src!r} -> {hop_tgt!r}"
                    + (f": it is flagged: {flag}" if flag else ""))
        hop = Hop(model_id=model_id, src=hop_src, tgt=hop_tgt,
                  arch=capability.arch, license=capability.license,
                  license_tier=capability.license_tier,
                  size_mb=capability.size_mb, dedicated=capability.dedicated,
                  flagged=capability.flagged)
        return Route(hop_src, hop_tgt, (hop,), prefer="pinned", max_hops=1)


_DECODE_KEYWORDS = ("num_beams", "max_new_tokens", "length_penalty",
                    "no_repeat_ngram_size")


def _deprecated_loader_keywords(generation: Optional[GenerationConfig],
                                deprecated: dict):
    """Map the deprecated keywords of ``load_translator``.

    :return: the generation config and ``max_routes``.
    """
    unknown = set(deprecated) - set(_DECODE_KEYWORDS) - {"max_routes"}
    if unknown:
        raise TypeError("load_translator() got unexpected keyword argument(s): "
                        + ", ".join(sorted(unknown)))
    max_routes = 10
    if "max_routes" in deprecated:
        warnings.warn("load_translator(max_routes=...) is deprecated; pass "
                      "limit= to Translator.routes()",
                      DeprecationWarning, stacklevel=3)
        max_routes = deprecated.pop("max_routes")
    if deprecated:
        if generation is not None:
            raise TypeError("pass the decode settings in generation=, not "
                            "also as " + ", ".join(sorted(deprecated)))
        names = ", ".join(f"{k}=" for k in sorted(deprecated))
        warnings.warn(f"load_translator({names}...) is deprecated; pass "
                      f"generation=GenerationConfig({names}...)",
                      DeprecationWarning, stacklevel=3)
        generation = GenerationConfig(**deprecated)
    return generation, max_routes


def load_translator(models: Optional[Sequence[str]] = None, *,
                    model: Optional[str] = None,
                    prefer: str = "fewest_hops",
                    max_hops: int = 2,
                    precision: Optional[str] = "int8",
                    include_noncommercial: bool = False,
                    exclude_flagged: bool = False,
                    min_chrf: Optional[float] = None,
                    pivot_preference: Sequence[str] = DEFAULT_PIVOT_PREFERENCE,
                    pivot_ranking: str = "auto",
                    max_model_mb: Union[int, None, _Unset] = UNSET,
                    count_cached_as_free: Union[bool, _Unset] = UNSET,
                    oversize_fallback: Union[bool, _Unset] = UNSET,
                    generation: Optional[GenerationConfig] = None,
                    model_cache_size: int = DEFAULT_MODEL_CACHE_SIZE,
                    max_loaded_mb: Optional[int] = DEFAULT_MAX_LOADED_MB,
                    max_concurrent_translations: Optional[int] =
                    DEFAULT_MAX_CONCURRENT_TRANSLATIONS,
                    fetch_on_demand: bool = True,
                    providers: Optional[Sequence[ProviderSpec]] = None,
                    threads: Optional[int] = None,
                    **deprecated) -> Translator:
    """Build a :class:`Translator` over the registry.

    The default graph is every int8 model that is not non-commercial.
    ``docs/translate.md`` has a table of the options.

    :param models: exact registry ids to route over; overrides every filter.
    :param model: one registry id; short for ``models=[model]``.
    :param prefer: ``"fewest_hops"`` or ``"dedicated"``.
    :param max_hops: most models on one route.
    :param precision: ``"int8"``, ``"fp32"``, or ``None`` for both.
    :param include_noncommercial: add the non-commercial models.
    :param exclude_flagged: drop each quality-flagged model.
    :param min_chrf: drop each model measured below this chrF.
    :param pivot_preference: pivot languages, in order of preference.
    :param pivot_ranking: ``"auto"``, ``"phonological"`` or ``"table"``.
    :param max_model_mb: largest model a route may use, in MB; ``None`` is no
        cap; unset reads ``LINGUONNX_MAX_MODEL_MB``.
    :param count_cached_as_free: whether a cached model is exempt from
        ``max_model_mb``.
    :param oversize_fallback: whether a pair no model under the cap serves may
        use the smallest oversized model that does.
    :param generation: decoding settings of every hop; ``None`` is
        ``GenerationConfig()``.
    :param model_cache_size: loaded models kept in memory.
    :param max_loaded_mb: size budget of the loaded-model cache, or ``None``.
    :param max_concurrent_translations: translations that run at once, or
        ``None``.
    :param fetch_on_demand: whether an uncached model may be downloaded.
    :param providers: ONNX Runtime execution providers; see
        :mod:`linguonnx.providers`.
    :param threads: intra-op threads of each ONNX Runtime session; ``None``
        reads ``LINGUONNX_THREADS``, and unset is the ONNX Runtime default.

    The keywords ``num_beams``, ``max_new_tokens``, ``length_penalty``,
    ``no_repeat_ngram_size`` and ``max_routes`` are deprecated. They still
    work and emit a :class:`DeprecationWarning`.
    """
    generation, max_routes = _deprecated_loader_keywords(generation, deprecated)
    if model is not None:
        models = [model] if models is None else list(models) + [model]
    entries = _select_entries(precision, include_noncommercial, models,
                              exclude_flagged=exclude_flagged,
                              min_chrf=min_chrf)
    left_out = {} if models is not None else _left_out(
        list_models(kind="translate"), precision, include_noncommercial,
        exclude_flagged, min_chrf)
    if not entries:
        raise ValueError("no translation models matched the given filters")
    waive_budget = models is not None and isinstance(max_model_mb, _Unset) \
        and not operator_budget_is_set()
    if waive_budget:
        # A named model waives the library's size cap, not one the operator
        # set through the environment.
        max_model_mb = None
    return Translator(entries, prefer=prefer, max_hops=max_hops,
                      enforce_download_budget=not waive_budget,
                      pivot_preference=pivot_preference, max_routes=max_routes,
                      pivot_ranking=pivot_ranking, max_model_mb=max_model_mb,
                      count_cached_as_free=count_cached_as_free,
                      oversize_fallback=oversize_fallback,
                      generation=generation,
                      model_cache_size=model_cache_size,
                      max_loaded_mb=max_loaded_mb,
                      max_concurrent_translations=max_concurrent_translations,
                      fetch_on_demand=fetch_on_demand,
                      left_out=left_out,
                      providers=providers, threads=threads)
