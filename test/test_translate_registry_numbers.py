"""The registry counts that the docs quote, recounted from the committed registry.

No network. `count_cached_as_free=False` and the cleared size variables make
each count independent of the host cache. When a count changes, update this
file and every doc that quotes the number.
"""

import re
from pathlib import Path

import pytest

from linguonnx.model_manager import list_models
from linguonnx.translate import load_translator

# Recount with:
#   load_translator(max_model_mb=CAP, count_cached_as_free=False)
LANGUAGES_UNCAPPED = 606
LANGUAGES_UNDER_500 = 255
FALLBACK_STEPS_UNDER_500 = 40

# README.md's "What ships" table and docs/models.md's opening paragraph quote
# these directly off `linguonnx/model_index/translate.json` and `lid.json`.
# Recount with:
#   len(list_models(kind="translate"))                        -> entries
#   {v["hf_repo"] for v in translate.json.values() if "hf_repo" in v}  -> models
#   Counter(v.get("precision") for v in translate.json.values())
#                                               -> int8/fp32/rule-based split
TRANSLATE_ENTRIES = 455
TRANSLATE_INT8_ENTRIES = 225
TRANSLATE_FP32_ENTRIES = 226
TRANSLATE_RULE_ENTRIES = 4
TRANSLATE_MODELS = 226
LID_ENTRIES = 12
LID_MODELS = 6


@pytest.fixture(autouse=True)
def _no_inherited_limits(monkeypatch):
    """The counts read the registry, not the operator's environment.

    `LINGUONNX_MAX_DOWNLOAD_MB` caps which oversized models the fallback may
    escalate to, so a value set by another test changes every count below.
    """
    monkeypatch.delenv("LINGUONNX_MAX_DOWNLOAD_MB", raising=False)
    monkeypatch.delenv("LINGUONNX_MAX_MODEL_MB", raising=False)


def capped(max_model_mb=None, **kwargs):
    return load_translator(max_model_mb=max_model_mb,
                           count_cached_as_free=False, **kwargs)


class TestTheDocumentedCoverageNumbers:

    def test_the_uncapped_registry_reaches_this_many_languages(self):
        assert len(capped().available_languages) == LANGUAGES_UNCAPPED

    def test_a_500_mb_cap_as_a_filter_deletes_most_of_them(self):
        assert len(capped(500).available_languages) == LANGUAGES_UNDER_500

    def test_the_fallback_gets_all_of_them_back(self):
        """The headline claim of `oversize_fallback`, on the real registry."""
        kept = capped(500, oversize_fallback=True)
        assert len(kept.available_languages) == LANGUAGES_UNCAPPED

    def test_the_cap_still_costs_something_without_the_fallback(self):
        """A 500 MB cap without the fallback reaches fewer languages."""
        assert len(capped(500).available_languages) \
            < len(capped().available_languages)

    def test_the_documented_escalation_step_count(self):
        """The distinct oversized model sizes above 500 MB, which bound the
        escalation steps of `oversize_fallback`."""
        graph = capped(500, oversize_fallback=True).graph
        got = len(graph._fallback_steps(graph._index))
        assert got == FALLBACK_STEPS_UNDER_500, (
            f"{got} distinct oversized model sizes above 500 MB, not "
            f"{FALLBACK_STEPS_UNDER_500}. Set FALLBACK_STEPS_UNDER_500 to {got}, "
            f"and update any doc that quotes the number.")


class TestTheWorkedExamplesInTheDocs:
    """The `docs/routing.md` code blocks, run."""

    def test_a_small_model_still_serves_en_ca(self):
        tx = capped(500, oversize_fallback=True)
        assert tx.route("en", "ca").model_ids == ("opus-mt-en-ca-int8",)

    def test_tuvan_falls_back_to_madlad(self):
        tx = capped(500, oversize_fallback=True)
        route = tx.route("en", "tyv")
        assert route.model_ids == ("madlad400-3b-mt-int8",)
        assert route.waived_size_cap == 500

    def test_tuvan_is_unroutable_without_the_fallback(self):
        assert not capped(500).can_translate("en", "tyv")

    @pytest.mark.parametrize("src,tgt", [("pt", "ru"), ("nl", "fi"),
                                         ("pt", "eu")])
    def test_the_chains_the_docs_name_still_route_under_500_mb(self, src, tgt):
        assert capped(500).can_translate(src, tgt)


class TestTheDocumentedRegistrySizeNumbers:
    """The registry size that `README.md`'s "What ships" table and
    `docs/models.md`'s opening paragraph state: the entry count, the
    int8/fp32 split and the count of distinct HuggingFace models. These
    counts are independent of the routing counts above.
    """

    def test_the_translate_registry_entry_count(self):
        got = len(list_models(kind="translate"))
        assert got == TRANSLATE_ENTRIES, (
            f"translate.json holds {got} entries, not "
            f"{TRANSLATE_ENTRIES}. Update TRANSLATE_ENTRIES above, and "
            f"correct the same count in README.md's \"What ships\" table and "
            f"the opening paragraphs of docs/models.md.")

    def test_the_lid_registry_entry_count(self):
        got = len(list_models(kind="lid"))
        assert got == LID_ENTRIES, (
            f"lid.json holds {got} entries, not {LID_ENTRIES}. Update "
            f"LID_ENTRIES above, and correct the same count in README.md's "
            f"\"What ships\" table and docs/models.md's \"What is in the LID "
            f"registry\" section (including the Python example at the end of "
            f"that section).")

    def test_the_translate_precision_split(self):
        from collections import Counter

        entries = list_models(kind="translate")
        got = Counter(v.get("precision") for v in entries.values())
        assert (got["int8"], got["fp32"], got[None]) == (
            TRANSLATE_INT8_ENTRIES, TRANSLATE_FP32_ENTRIES,
            TRANSLATE_RULE_ENTRIES), (
            f"translate.json has {got['int8']} int8, {got['fp32']} fp32 "
            f"and {got[None]} rule-based entries, not "
            f"{TRANSLATE_INT8_ENTRIES} int8, {TRANSLATE_FP32_ENTRIES} fp32 "
            f"and {TRANSLATE_RULE_ENTRIES} rule-based. Update "
            f"TRANSLATE_INT8_ENTRIES, TRANSLATE_FP32_ENTRIES and "
            f"TRANSLATE_RULE_ENTRIES above, and "
            f"correct the same split in README.md's \"What ships\" table and "
            f"docs/models.md's opening paragraph.")

    def test_the_distinct_translate_model_count(self):
        entries = list_models(kind="translate")
        got = len({v["hf_repo"] for v in entries.values() if "hf_repo" in v})
        assert got == TRANSLATE_MODELS, (
            f"translate.json spans {got} distinct HuggingFace repos, not "
            f"{TRANSLATE_MODELS}. Update TRANSLATE_MODELS above, and "
            f"correct the same count in README.md's \"What ships\" table and "
            f"docs/models.md's opening paragraph (\"N entries is ... across N "
            f"models\").")

    def test_the_distinct_lid_model_count(self):
        entries = list_models(kind="lid")
        got = len({v["hf_repo"] for v in entries.values()})
        assert got == LID_MODELS, (
            f"lid.json spans {got} distinct HuggingFace repos, not "
            f"{LID_MODELS}. A new LID model also "
            f"needs a row in docs/models.md's \"What is in the LID registry\" "
            f"table. Update LID_MODELS above, and correct the model count in "
            f"README.md's \"What ships\" table (\"N models, ... labels, ... "
            f"MB to ... GB\").")


# Every family documented in the `docs/models.md` translation table, as the
# `hf_repo` prefix pattern that identifies it. This is not a list of model
# ids: a family like `aina-translator-*` is one documented row that covers
# many repos.
DOCUMENTED_TRANSLATE_FAMILIES = [
    r"^OpenVoiceOS-Model-Exports/madlad400-3b-mt-onnx$",
    r"^OpenVoiceOS-Model-Exports/nllb-200-distilled-600M-onnx$",
    r"^OpenVoiceOS-Model-Exports/m2m100-418M-onnx$",
    r"^OpenVoiceOS-Model-Exports/m2m100-1\.2B-onnx$",
    r"^OpenVoiceOS-Model-Exports/m2m100-418M-smugri-onnx$",
    r"^OpenVoiceOS-Model-Exports/liv4ever-mt-onnx$",
    r"^OpenVoiceOS-Model-Exports/AKK[-_].+-onnx$",
    r"^OpenVoiceOS-Model-Exports/cuneiformBase-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/indictrans2-en-indic-1B-onnx$",
    r"^OpenVoiceOS-Model-Exports/indictrans2-en-indic-dist-200M-onnx$",
    r"^OpenVoiceOS-Model-Exports/indictrans2-indic-en-dist-200M-onnx$",
    r"^OpenVoiceOS-Model-Exports/indictrans2-indic-indic-dist-320M-onnx$",
    r"^OpenVoiceOS-Model-Exports/aina-translator-.+-onnx$",  # includes aina-es-oc's own repo
    r"^OpenVoiceOS-Model-Exports/nos-coda_iacobus-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/nos-mt-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/mt-hitz-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/m2m100_418[Mm][-_].+-onnx$",  # African fine-tunes
    r"^OpenVoiceOS-Model-Exports/nllb_200_distilled_600m-[a-z]{3}-[a-z]{3}-onnx$",  # DSFSI fine-tunes
    r"^OpenVoiceOS-Model-Exports/translate-eus-cat-onnx$",
    r"^OpenVoiceOS-Model-Exports/translate-oci-cat-onnx$",
    r"^OpenVoiceOS-Model-Exports/arat5-arabic-dialects-translation-onnx$",
    r"^OpenVoiceOS-Model-Exports/vinai-translate-vi2en-v2-onnx$",
    r"^OpenVoiceOS-Model-Exports/opus-mt-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/afrigloss-opus-mt-.+-onnx$",
    r"^OpenVoiceOS-Model-Exports/IbRo-nllb-onnx$",
    r"^OpenVoiceOS-Model-Exports/afrigloss-nllb-(600m|1\.3b)-onnx$",
    r"^OpenVoiceOS-Model-Exports/Plume(32|128)k-onnx$",
    r"^OpenVoiceOS-Model-Exports/madlad400-3b-mt-(oc_aranes|ast-an-oc_aranes|es_ES|es_419)-onnx$",
]


class TestTheCatalogueIsComplete:
    """Every family in `translate.json` has a row in `docs/models.md`.

    A registry entry with no documented row hides its model and its licence
    from a user who reads the docs. Matching is by `hf_repo` pattern, not by
    exact `model_id`, so one documented family covers every repo in it.
    """

    def test_every_translate_hf_repo_belongs_to_a_documented_family(self):
        registry = list_models(kind="translate")
        repos = sorted({entry["hf_repo"] for entry in registry.values()
                        if "hf_repo" in entry})
        patterns = [re.compile(p) for p in DOCUMENTED_TRANSLATE_FAMILIES]
        undocumented = [r for r in repos
                        if not any(p.match(r) for p in patterns)]
        assert not undocumented, (
            f"{len(undocumented)} hf_repo(s) in translate.json belong to no "
            f"family documented in docs/models.md: {undocumented}. Add a row for it to the "
            f"per-model table in docs/models.md (arch, coverage, size range, "
            f"licence - taken from translate.json, never from a model card or "
            f"memory), then add a matching prefix pattern to "
            f"DOCUMENTED_TRANSLATE_FAMILIES above so this test tracks it.")

    def test_every_rule_based_model_is_named_in_the_docs(self):
        """A rule-based entry has no `hf_repo` to match a family by, so its
        `model_id` has to appear in docs/models.md instead."""
        docs = (Path(__file__).resolve().parent.parent / "docs" / "models.md") \
            .read_text(encoding="utf-8")
        undocumented = sorted(model_id for model_id, entry
                              in list_models(kind="translate").items()
                              if entry["arch"] == "rules"
                              and f"`{model_id}`" not in docs)
        assert not undocumented, (
            f"rule-based model(s) {undocumented} are not named in "
            f"docs/models.md; add a row for each to the per-model table")
