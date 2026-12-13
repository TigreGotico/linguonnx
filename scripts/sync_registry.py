#!/usr/bin/env python3
"""Regenerate ``linguonnx/model_index/*.json`` from the HuggingFace API.

The registries are **generated**, not hand-maintained. Exports land in the
``OpenVoiceOS-Model-Exports`` org faster than a human can copy file lists into JSON, and a
stale registry is not a cosmetic problem: a missing entry means a language pair
silently routes the long way round, and a *wrong* entry means the router picks
a model that cannot do the pair and returns fluent text in the wrong language.

Run it::

    python scripts/sync_registry.py            # rewrite the JSON in place
    python scripts/sync_registry.py --check    # exit 1 if the committed JSON drifted

Generated, but not the only author
----------------------------------

The registry also holds facts a crawl cannot produce: a ``quality`` block of
chrF numbers measured against a FLORES-200/MAFAND reference, ``notes``
caveats found by reading real output, and ``language_flags`` naming a single
language a model advertises and cannot actually write. So the merge is a positive rule - this
script owns :data:`GENERATED_KEYS` and may overwrite or remove those; every
other field in a committed entry survives untouched, and
:data:`HUMAN_OWNED_KEYS` survive even against a competing generated value.
Disagreements are printed rather than applied, and a run that would destroy
curated content refuses to write. See :func:`merge_preserving`.

What is derived from where
--------------------------

Everything that can be read off the Hub is read off the Hub:

``arch``
    ``config.model_type`` from the repo's own config. ``marian`` is Marian.
    Otherwise the tokenizer decides: a repo with ``vocab.json`` reads ids
    straight out of it (M2M100), a repo without one uses fairseq's
    ``id = sp_id + 1`` convention (NLLB). This is a file-level fact, not a
    guess from the repo name.
``license``
    ``cardData.license`` when the card has YAML front matter. Most opus-mt
    exports do not, so the fallback is the ``**License:** ...`` line the export
    script writes into the README body. There is no third fallback: a repo
    whose licence cannot be read is skipped, because "probably Apache" is not
    a licence claim this library is willing to publish.
``languages`` (multilingual models)
    ``additional_special_tokens`` in ``special_tokens_map.json`` - the model's
    own tokenizer metadata. Never a list typed out here.
``pair`` (bilingual models)
    The repo name, **cross-checked against the base model named in the card**.
    See :func:`_marian_pair` - this is where the sharp edges are.
``size_mb``
    Summed blob sizes of the files the entry actually references. Not the
    repo total: the repos carry a ``decoder_model_merged.onnx`` that linguonnx
    never downloads.

Sharp edges, and why the base-model cross-check exists
------------------------------------------------------

A repo called ``opus-mt-en-pl-onnx`` is not necessarily an export of
``Helsinki-NLP/opus-mt-en-pl``. Several are exports of *group* models:

- ``opus-mt-pt-en-onnx`` is ``opus-mt-ROMANCE-en`` - multi-*source*. Harmless:
  the source language is inferred from the text, so ``pt -> en`` still holds.
- ``opus-mt-en-pl-onnx`` is ``opus-mt-en-sla`` - multi-*target*. **Not**
  harmless: without a ``>>pol<<`` prefix token on the input the model picks a
  Slavic language on its own and you get Czech. The token is recorded as
  ``target_token`` and applied automatically by ``TranslationModel.translate``.
- ``opus-mt-en-pt``/``en-tr``/``en-ko`` are ``tc-big`` variants - a bigger
  model for the same pair, and a different licence (cc-by-4.0, not apache-2.0).

So: when the base model's target segment differs from the repo's target, a
target token is **required**. If the README does not show one, the entry is
skipped rather than published with a coverage claim that cannot be honoured.

A repo whose *name* spells a side with a language family - ``opus-mt-itc-itc``,
``opus-mt-mul-en``, ``opus-mt-sla-en`` - has no pair at all. ``itc`` is the
Italic family, not a language, so nobody can ask for it; minting
``pair: ["itc", "itc"]`` published 645 MB of a working Romance model as an
edge no caller could reach, with the mandatory prefix token missing because
the "base target differs from repo target" test cannot fire when both sides
say ``itc``. Those repos take the ``>>xxx<<`` path instead: coverage and
target token both read out of the export's own ``vocab.json``. See
:func:`_marian_group_languages`.

What is *not* written
---------------------

Every repo this script refuses is recorded in ``model_index/skipped.json``,
next to the registries. A skip used to be a line on stderr and nothing else,
which is how 43 published models stayed invisible: ``--check`` diffs the
committed JSON against a fresh one, and a repo that fails extraction on every
run is missing from both sides of that diff every time. Committed, a dropped
model becomes a reviewable diff.
"""

from registry.write import main


if __name__ == "__main__":
    raise SystemExit(main())
