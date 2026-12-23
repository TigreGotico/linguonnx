"""Registry -> loaded ONNX translation model.

One class, :class:`TranslationModel`, covers all three architectures. What
differs between them is only *how the target language is chosen*, and that is
the part which fails silently if you get it wrong - the model happily produces
fluent text in the wrong language and nothing raises. So it is concentrated in
:meth:`TranslationModel.translate` and stated per architecture:

``m2m100``
    Source language goes on the *input* as the first token; target language is
    forced as the decoder's first generated token
    (``forced_bos_token_id = lang_id(tgt)``).
``nllb``
    Same mechanism, but the codes are FLORES-200 (``por_Latn``), so the
    language *and* the script are selected together.
``mbart``
    Source language goes on the *input* after ``</s>``; target language is
    the decoder's start token (``decoder_start_token_id = lang_id(tgt)``),
    not a generated one. The codes are mBART's own (``vi_VN``, ``en_XX``).
``marian``
    Nothing to select. The model is the pair. A target token is only used by
    the multi-target ``tc-big``/``ROMANCE`` models, and only on request.
``madlad``
    A ``<2xx>`` piece prepended to the *input* text, not a forced decoder id.
``indictrans2``
    A ``<src_tag> <tgt_tag> `` prefix on preprocessed text, where "preprocessed"
    includes transliterating Indic scripts into Devanagari - which then has to
    be undone on the output.
``opennmt-bpe``
    Nothing to select; the model is the pair. The work is Moses tokenisation
    and BPE, on both ends.
``causal-lm``
    A decoder-only model prompted with both language tags. The entry's
    ``prompt_template`` is the prompt from the model card.
``rules``
    No ONNX graph and no download. The entry's ``callable`` names a Python
    function, ``module:function``, that translates one line, and the model is
    the pair. :mod:`pt2barranquenho` and :mod:`pt2mirandese` are such models.

The per-architecture parts of that live in
:mod:`linguonnx.translate.preprocess`, one :class:`~preprocess.Pipeline` each,
so that encoding and decoding for an architecture are written next to each
other and cannot drift apart.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
from dataclasses import replace
import functools
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from linguonnx.limits import (MAX_ENCODER_TOKENS, DecodeError, OutputTruncatedError,
                              has_visible_content)
from linguonnx.model_manager import (ensure_model_files, list_models,
                                      registry_entry)
from linguonnx.providers import ProviderSpec, make_session
from linguonnx.translate.decode import (CausalLMDecoder, GenerationConfig,
                                        Seq2SeqDecoder)
from linguatag import likely_script
from linguonnx.translate.graph import (Capability, NoRouteError,
                                       entry_runnability,
                                       normalize_tag)
from linguonnx.translate.preprocess import Pipeline, pipeline_for
from linguonnx.translate.quality import (counterpart_model_id,
                                         flagged_languages,
                                         language_flag_reason,
                                         quality_flag_reasons)
from linguonnx.translate.segment import UNSPACED_SCRIPTS, split_sentences
from linguonnx.translate.tokenizers import load_tokenizer

#: The n-gram guard of the second pass after an output reaches max_new_tokens.
REPEAT_GUARD = 3

LOG = logging.getLogger(__name__)

__all__ = ["TranslationModel", "capability_from_entry"]


#: Environment variable read when ``threads`` is not given.
THREADS_ENV_VAR = "LINGUONNX_THREADS"


def resolve_threads(threads: Optional[int] = None) -> Optional[int]:
    """Return the intra-op thread count: ``threads``, else
    ``LINGUONNX_THREADS``, else ``None`` (the ONNX Runtime default)."""
    if threads is None:
        raw = os.environ.get(THREADS_ENV_VAR, "").strip()
        if not raw:
            return None
        if not (raw.isascii() and raw.isdigit()):
            raise ValueError(f"{THREADS_ENV_VAR} must be a non-negative int, got {raw!r}")
        return int(raw)
    if not isinstance(threads, int) or threads < 0:
        raise ValueError(f"threads must be a non-negative int, got {threads!r}")
    return threads


def _session(path: Path, providers: Optional[Sequence[ProviderSpec]] = None,
             threads: Optional[int] = None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = \
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    threads = resolve_threads(threads)
    if threads is not None:
        options.intra_op_num_threads = threads
    return make_session(path, providers=providers, sess_options=options)


def capability_from_entry(entry: Dict,
                          registry: Optional[Dict[str, Dict]] = None) -> Capability:
    """Turn one ``translate.json`` entry into a graph :class:`Capability`.

    Bilingual entries carry ``pair``; multilingual entries carry ``languages``.
    Both are stored in BCP-47 and normalised again here, so a hand-built
    entry gets the same nodes. The model's own codes are in ``native_codes``.

    A quality flag and a language flag hold for both precisions of an export,
    so ``registry`` supplies the other precision's entry.
    """
    counterpart = (registry or {}).get(counterpart_model_id(entry["model_id"]))
    flag_sources = [e for e in (entry, counterpart) if e]
    langs = frozenset(normalize_tag(code) for code in entry.get("languages", ()))
    # An instruction-prefixed model can only do what it has an instruction
    # for, so its registered prefixes *are* its coverage. Deriving the edges
    # from them rather than restating them keeps the two from drifting: a
    # route the graph offers is a prefix the pipeline can find.
    # A model trained on a few directions over its languages states them as
    # `directions`, a list of [src, tgt] edges.
    templates = entry.get("prefix_templates")
    if templates:
        directions = frozenset(
            tuple(normalize_tag(code) for code in key.split(">", 1))
            for key in templates)
    elif entry.get("directions"):
        directions = frozenset(
            (normalize_tag(src), normalize_tag(tgt))
            for src, tgt in entry["directions"])
    else:
        directions = None
    pair = entry.get("pair")
    src_langs = entry.get("src_languages")
    tgt_langs = entry.get("tgt_languages")
    return Capability(
        model_id=entry["model_id"],
        arch=entry["arch"],
        license=entry["license"],
        license_tier=entry["license_tier"],
        size_mb=int(entry["size_mb"]),
        languages=langs,
        pair=(normalize_tag(pair[0]), normalize_tag(pair[1])) if pair else None,
        directions=directions,
        src_languages=frozenset(normalize_tag(c) for c in src_langs)
            if src_langs is not None else None,
        tgt_languages=frozenset(normalize_tag(c) for c in tgt_langs)
            if tgt_langs is not None else None,
        provenance_org=entry.get("provenance_org"),
        release_date=entry.get("release_date"),
        precision=entry.get("precision"),
        source_variety=entry.get("source_variety"),
        quality=entry.get("quality"),
        flagged=bool(quality_flag_reasons(entry, counterpart)),
        barred_targets={normalize_tag(lang): language_flag_reason(e, lang, "target")
                        for e in flag_sources
                        for lang in flagged_languages(e, "target")},
        barred_sources={normalize_tag(lang): language_flag_reason(e, lang, "source")
                        for e in flag_sources
                        for lang in flagged_languages(e, "source")},
    )


class TranslationModel:
    """A single loaded translation model. Graphs load lazily, on first use."""

    def __init__(self, model_id: str, entry: Optional[Dict] = None,
                 enforce_download_budget: bool = True,
                 providers: Optional[Sequence[ProviderSpec]] = None,
                 threads: Optional[int] = None):
        """``enforce_download_budget=False`` is for a model the caller named
        by hand under no operator budget: :func:`load_translator` waives the
        *router's* size cap there, and the download check has to be waived
        with it or the route it plans cannot be executed. It never overrides
        ``LINGUONNX_MAX_DOWNLOAD_MB`` - see
        :func:`linguonnx.limits.operator_budget_is_set`.

        ``providers`` selects the ONNX Runtime execution providers for the
        encoder/decoder/decoder-with-past sessions; see
        :mod:`linguonnx.providers`. ``threads`` is the intra-op thread
        count of those sessions; see :func:`resolve_threads`.
        """
        self.model_id = model_id
        self._enforce_download_budget = enforce_download_budget
        self._providers = providers
        self._threads = threads
        self.entry = entry or registry_entry(model_id, kind="translate")
        self.arch = self.entry["arch"]
        self.capability = capability_from_entry(
            self.entry, list_models(kind="translate"))
        self._files: Optional[Dict[str, Path]] = None
        self._decoder: Optional[Seq2SeqDecoder] = None
        self._tokenizer = None
        self._config: Optional[Dict] = None
        self._banned_token_ids: Optional[FrozenSet[int]] = None
        self._rules: Optional[Callable[[str], str]] = None
        # Threads share this object, so the lazy builds below take this lock:
        # a cold model is downloaded and its sessions built once. Reentrant
        # because the decoder build reads `files`.
        self._build_lock = threading.RLock()
        # BCP-47 -> the model's own code, one row per language the entry
        # routes. `scripts/sync_registry.py` writes the full table; nothing
        # here derives a code from a tag.
        if "native_codes" not in self.entry:
            raise ValueError(
                f"{model_id}: the registry entry has no `native_codes`; run "
                f"scripts/sync_registry.py to write the table")
        self._to_native: Dict[str, str] = dict(self.entry["native_codes"])

    # -- lazy loading -----------------------------------------------------

    @property
    def files(self) -> Dict[str, Path]:
        if self._files is None:
            with self._build_lock:
                if self._files is None:
                    self._files = ensure_model_files(
                        self.model_id, kind="translate",
                        enforce_budget=self._enforce_download_budget)
        return self._files

    @property
    def config(self) -> Dict:
        if self._config is None:
            with open(self.files["config"], encoding="utf-8") as handle:
                self._config = json.load(handle)
        return self._config

    @property
    def banned_token_ids(self) -> FrozenSet[int]:
        """Single-token ids this model's own ``generation_config.json`` bans.

        HiTZ's Marian exports (and others) carry ``bad_words_ids`` for exactly
        the failure this guards against: the decoder's own
        ``decoder_start_token_id``/``pad_token_id`` occasionally outscores
        every real word at generation step 1, and upstream already named the
        id to ban - a plain generation loop just has to read it. Multi-token
        entries are a `transformers` phrase-ban feature this decoder does not
        implement; they are skipped rather than silently truncated to their
        first id, which could ban a token this model needs.
        """
        if self._banned_token_ids is None:
            banned: set = set()
            path = self.files.get("generation_config")
            if path is not None and path.exists():
                with open(path, encoding="utf-8") as handle:
                    gen_config = json.load(handle)
                for entry in gen_config.get("bad_words_ids") or ():
                    if isinstance(entry, (list, tuple)) and len(entry) == 1:
                        banned.add(int(entry[0]))
                    else:
                        LOG.warning(
                            "%s: ignoring multi-token bad_words_ids entry %r; "
                            "linguonnx's decoder only bans single tokens",
                            self.model_id, entry)
            self._banned_token_ids = frozenset(banned)
        return self._banned_token_ids

    @property
    def declared_forced_bos_token_id(self) -> Optional[int]:
        """The target token this export bakes into its own generation config.

        A bilingual fine-tune of a multilingual model has exactly one target,
        and upstream writes it down: every Masakhane
        ``m2m100_418M_*_rel_news_ft`` carries ``forced_bos_token_id`` in its
        ``generation_config.json``. That is a fact about the weights, and it
        outranks anything derived from a language tag - especially here, where
        the low-resource target has **no token of its own** and Masakhane
        reused Swahili's slot (``__sw__``, id 128088) for it. No amount of
        correct BCP-47 reasoning about Bambara produces that id.

        Only read for a bilingual (``pair``) entry. A multi-target export
        picks its target per call and correctly declares none - M2M100-418M
        and ``-smugri`` both do - so honouring one there would pin every
        request to a single language.
        """
        if not self.capability.pair:
            return None
        path = self.files.get("generation_config")
        if path is None or not path.exists():
            return None
        with open(path, encoding="utf-8") as handle:
            declared = json.load(handle).get("forced_bos_token_id")
        return None if declared is None else int(declared)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            with self._build_lock:
                if self._tokenizer is None:
                    self._tokenizer = self._build_tokenizer()
        return self._tokenizer

    def _build_tokenizer(self):
        # Declared languages are in routing spelling and go back to the
        # model's own codes. A directional entry declares them in
        # `src_languages`/`tgt_languages`. An entry with none passes an empty
        # sequence, and `load_tokenizer` reads the codes from the export.
        declared = (self.entry.get("languages")
                    or self.entry.get("src_languages")
                    or self.entry.get("tgt_languages"))
        codes = self.native_codes if declared else ()
        return load_tokenizer(
            self.arch, self.files, codes, pair=self.entry.get("pair"))

    @property
    def rules(self) -> Callable[[str], str]:
        """The line translator a ``rules`` entry names in its ``callable``.

        The entry's optional ``then`` list holds further ``callable`` steps,
        each applied to the output of the one before.

        A caller who pins the model with ``model=`` skips the router's
        runnability check, so the same check runs here and the error names the
        extra to install instead of a bare ``ModuleNotFoundError``.
        """
        if self._rules is None:
            runnable, reason = entry_runnability(self.entry)
            if not runnable:
                raise NoRouteError(
                    f"{self.model_id} covers this pair but cannot be run: "
                    f"{reason}")
            steps = [self.entry] + self.entry.get("then", [])
            functions = [
                functools.partial(
                    getattr(importlib.import_module(module), function),
                    **step.get("callable_args", {}))
                for step in steps
                for module, _, function in [step["callable"].partition(":")]]

            def run(line: str) -> str:
                for function in functions:
                    line = function(line)
                return line
            self._rules = run
        return self._rules

    @property
    def pipeline(self) -> Pipeline:
        """The pre/post-processing pair for this model's architecture."""
        return pipeline_for(self.arch)

    @property
    def decoder(self) -> Seq2SeqDecoder:
        if self._decoder is None:
            with self._build_lock:
                if self._decoder is None:
                    self._decoder = self._build_decoder()
        return self._decoder

    def _build_decoder(self) -> Seq2SeqDecoder:
        if self.arch == "causal-lm":
            return CausalLMDecoder(
                _session(self.files["model"], self._providers, self._threads),
                eos_id=int(self.config["eos_token_id"]),
                pad_id=int(self.config["pad_token_id"]),
                max_input_tokens=self._max_input_tokens(),
            )
        config = self.config
        # mBART's config names no start token: the pipeline supplies the
        # target language's tag per call instead.
        start = config.get("decoder_start_token_id")
        return Seq2SeqDecoder(
            _session(self.files["encoder"], self._providers, self._threads),
            _session(self.files["decoder"], self._providers, self._threads),
            _session(self.files["decoder_with_past"], self._providers, self._threads),
            eos_id=int(config["eos_token_id"]),
            pad_id=int(config["pad_token_id"]),
            decoder_start_id=None if start is None else int(start),
            max_input_tokens=self._max_input_tokens(),
        )

    def _max_input_tokens(self) -> int:
        """The tightest encoder bound that applies to this model.

        Three numbers can cap the input and the smallest wins: the
        library-wide `LINGUONNX_MAX_ENCODER_TOKENS`, the architecture's own
        frozen position table (IndicTrans2's is 256), and whatever the
        exported config records. Reading the config means a re-export with a
        different table is respected without a code change.
        """
        limits = [MAX_ENCODER_TOKENS]
        if self.pipeline.max_source_tokens is not None:
            limits.append(self.pipeline.max_source_tokens)
        for key in ("max_source_positions", "max_position_embeddings"):
            value = self.config.get(key)
            if isinstance(value, int) and value > 0:
                limits.append(value)
                break
        return min(limits)

    # -- languages --------------------------------------------------------

    @property
    def languages(self) -> frozenset:
        return self.capability.endpoints()

    @property
    def native_codes(self) -> Tuple[str, ...]:
        """Every language the entry declares, in *the model's own* spelling.

        The registry's ``languages`` list is normalised BCP-47 - that is what
        the routing graph needs - and it is not the spelling the export uses.
        ``normalize_tag('tl')`` is ``'fil'``; M2M100's only Tagalog token is
        ``__tl__``. Handing the normalised list to a tokenizer that reads it
        as the model's own codes is what silently misrouted 64 of
        M2M100-418M's 100 languages; see
        :class:`~linguonnx.translate.tokenizers.SpmSeq2SeqTokenizer`.

        The entry's ``native_codes`` table holds that translation. The
        declared order is preserved because NLLB's language block is still
        positional.
        """
        declared: List[str] = list(self.entry.get("languages") or ())
        if not declared:
            declared = list(self.entry.get("src_languages") or ())
            declared += [tag for tag in (self.entry.get("tgt_languages") or ())
                         if tag not in declared]
        if not declared:
            declared = list(self.capability.pair or ())
        out: List[str] = []
        for tag in declared:
            native = self.native_code(tag)
            if native not in out:
                out.append(native)
        return tuple(out)

    def native_code(self, tag: str) -> str:
        """BCP-47 ``pt`` -> this model's own code (``pt``, ``por_Latn``, ...)."""
        tag = normalize_tag(tag)
        if tag not in self._to_native:
            raise KeyError(
                f"{self.model_id} does not support {tag!r}; "
                f"it supports {len(self._to_native)} languages")
        return self._to_native[tag]

    # -- translation ------------------------------------------------------

    def translate(self, text: str, src: str, tgt: str,
                  config: Optional[GenerationConfig] = None,
                  target_token: Optional[str] = None) -> str:
        if not has_visible_content(text):
            return ""
        if self.entry.get("extra") and self.arch != "rules":
            # A pinned `model=` skips the router. Refuse before the files
            # download, not with an ImportError after.
            runnable, reason = entry_runnability(self.entry)
            if not runnable:
                raise NoRouteError(
                    f"{self.model_id} covers this pair but cannot be run: "
                    f"{reason}")
        if self.arch == "rules":
            # The rules work on one sentence or line at a time, so each line
            # is translated alone and the line breaks are kept.
            return "\n".join(self.rules(line) if line.strip() else line
                             for line in text.split("\n"))
        # These models translate one sentence at a time. Given more, they end
        # the sequence early and the rest of the text is lost.
        return "\n".join(
            self._translate_line(line, src, tgt, config, target_token)
            if has_visible_content(line) else line
            for line in text.split("\n"))

    def _translate_line(self, line: str, src: str, tgt: str,
                        config: Optional[GenerationConfig],
                        target_token: Optional[str]) -> str:
        parts = split_sentences(line)
        if len(parts) == 1:
            return self._translate_sentence(line, src, tgt, config, target_token)
        unspaced = likely_script(tgt) in UNSPACED_SCRIPTS
        pieces: List[str] = []
        for sentence, gap in parts:
            if has_visible_content(sentence):
                pieces.append(self._translate_sentence(sentence, src, tgt,
                                                       config, target_token))
            pieces.append("" if unspaced else gap or " ")
        return "".join(pieces).rstrip()

    def _translate_sentence(self, text: str, src: str, tgt: str,
                            config: Optional[GenerationConfig],
                            target_token: Optional[str]) -> str:
        config = config or GenerationConfig()
        # Without its prefix token a multi-target model writes another
        # language with no error. The caller's token wins over the registry's.
        if target_token is None:
            target_token = self.entry.get("target_token")
        if target_token is None and self.arch in ("marian", "madlad") \
                and not self.capability.pair:
            # A `<2xx>` prefix built per call. The registry holds the template
            # of a Marian group export; MADLAD's comes from its pipeline.
            template = (self.entry.get("target_token_template")
                        or self.pipeline.default_target_token_template)
            if template:
                target_token = template.format(code=self.native_code(tgt))
        banned = self.banned_token_ids
        if banned - config.banned_token_ids:
            # Merge rather than replace: a caller-supplied config may already
            # carry its own bans, and neither side should silently win.
            config = GenerationConfig(
                max_new_tokens=config.max_new_tokens, num_beams=config.num_beams,
                length_penalty=config.length_penalty,
                no_repeat_ngram_size=config.no_repeat_ngram_size,
                early_stopping=config.early_stopping,
                banned_token_ids=config.banned_token_ids | banned)
        pipeline = self.pipeline
        input_ids = pipeline.encode(self, text, src, tgt,
                                    target_token=target_token)
        def generate(cfg):
            return self.decoder.generate(
                input_ids, forced_bos_token_id=pipeline.forced_bos(self, tgt),
                decoder_start_token_id=pipeline.decoder_start(self, tgt),
                config=cfg)
        try:
            output_ids = generate(config)
        except OutputTruncatedError:
            if config.no_repeat_ngram_size:
                raise
            # A model stuck in a loop repeats a short token cycle until the
            # limit. One more pass that bans repeated trigrams ends the loop;
            # a text that is long, not looping, still raises.
            output_ids = generate(replace(config, no_repeat_ngram_size=REPEAT_GUARD))
        result = pipeline.decode(self, output_ids, src, tgt)
        if not has_visible_content(result):
            # The decoder produced *something* (empty `output_ids` already
            # raises DecodeError inside Seq2SeqDecoder) but every token it
            # emitted was special and gets stripped, so letting it through
            # would return "" instead of an error.
            raise DecodeError(
                f"{self.model_id} produced no visible output translating "
                f"{src!r} -> {tgt!r}; decoding emitted only special tokens")
        return result


@lru_cache(maxsize=None)
def load_model(model_id: str) -> TranslationModel:
    """Load (and memoise) one registry model, so a pivot chain reuses sessions."""
    return TranslationModel(model_id)
