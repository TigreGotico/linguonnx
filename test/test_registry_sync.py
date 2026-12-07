"""The generated registries have to be valid, and routable, without a network.

``translate.json`` and ``lid.json`` are produced by ``scripts/sync_registry.py``
from the HuggingFace API. Everything here reads the *committed* files, so it
runs offline and guards the artefact rather than the generator - except
:func:`test_committed_registry_matches_the_hub`, which is the drift check and
is marked ``network``.

The tests that matter most are the coverage ones. A registry entry is a
*claim*: "route src -> tgt through me". A wrong claim does not raise, it
returns fluent text in a language nobody asked for, so the claims are checked
against what each architecture can actually serve.
"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from linguonnx import model_manager
from linguonnx.translate import load_translator
from linguonnx.translate.graph import (LICENSE_TIERS, NoRouteError,
                                       _registry_runnability, normalize_tag)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_registry.py"


def _load_sync_registry():
    """Import ``scripts/sync_registry.py`` as a module, for unit-testing its
    pure functions (``_arch``, ``_marian_group_target_tokens``, ...) without
    a network call. It is a script, not a package, so it is not importable
    the normal way.
    """
    spec = importlib.util.spec_from_file_location("sync_registry", SYNC_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync_registry = _load_sync_registry()

TRANSLATE = model_manager.list_models(kind="translate")
#: Entries that run through ONNX graphs, as opposed to a rule-based Python
#: package (`arch: "rules"`), which has no files, no precision and no repo.
ONNX_TRANSLATE = sorted(model_id for model_id, entry in TRANSLATE.items()
                        if entry["arch"] != "rules")
RULE_TRANSLATE = sorted(model_id for model_id, entry in TRANSLATE.items()
                        if entry["arch"] == "rules")
LID = model_manager.list_models(kind="lid")

#: M2M100's 100 languages, per its own tokenizer, do **not** include Basque.
#: Everything Iberian routes through opus-mt for `eu`, and an entry that
#: claimed otherwise would make the router pick M2M100 and quietly emit
#: Spanish. This is the single most load-bearing fact in the registry.
M2M100_HAS_NO_BASQUE = "eu"


# ---------------------------------------------------------------------------
# Structural validity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_id", ONNX_TRANSLATE)
def test_translate_entry_is_complete(model_id):
    entry = TRANSLATE[model_id]
    for key in ("model_id", "hf_repo", "arch", "graphs", "side_files",
                "extra_files", "license", "license_tier", "size_mb",
                "precision"):
        assert key in entry, f"{model_id} is missing {key!r}"
    assert entry["model_id"] == model_id
    assert entry["hf_repo"].startswith("Linguonnx/")
    assert entry["arch"] in (
        "marian", "m2m100", "nllb", "madlad", "t5-prefix", "indictrans2",
        "opennmt-bpe",
        "pegasus-fast", "t5-fast", "mbart", "causal-lm")
    assert entry["precision"] in ("fp32", "int8")
    assert entry["size_mb"] > 0


@pytest.mark.parametrize("model_id", RULE_TRANSLATE)
def test_rule_based_entry_is_complete(model_id):
    """A rule-based entry names its callable and the extra that installs it,
    and claims no files, no precision and no download."""
    entry = TRANSLATE[model_id]
    assert entry["model_id"] == model_id
    module, _, function = entry["callable"].partition(":")
    assert module and function, f"{model_id}: callable is not module:function"
    assert entry["extra"].strip()
    assert entry["size_mb"] == 0
    for key in ("hf_repo", "graphs", "side_files", "extra_files", "onnx_file",
                "precision"):
        assert key not in entry, f"{model_id} carries {key!r}"
    assert model_manager.is_cached(model_id, kind="translate")
    assert model_manager.ensure_model_files(model_id, kind="translate") == {}


def test_rule_based_models_are_registered():
    """The list is pinned so an entry cannot drop out of the registry with
    nothing failing: the parametrized test above runs over zero entries then."""
    assert RULE_TRANSLATE == ["desacordo-pt-BR", "desacordo-pt-PT", "pt2barranquenho", "pt2mirandese"]


@pytest.mark.parametrize("model_id", sorted(TRANSLATE))
def test_translate_entry_declares_a_licence(model_id):
    entry = TRANSLATE[model_id]
    assert entry["license"].strip(), f"{model_id} has an empty licence"
    assert entry["license_tier"] in LICENSE_TIERS, \
        f"{model_id} has licence tier {entry['license_tier']!r}"


@pytest.mark.parametrize("model_id", ONNX_TRANSLATE)
def test_translate_entry_references_plausible_files(model_id):
    entry = TRANSLATE[model_id]
    expected = ({"model"} if entry["arch"] == "causal-lm"
                else {"encoder", "decoder", "decoder_with_past"})
    assert set(entry["graphs"]) == expected
    for name in entry["graphs"].values():
        assert name.endswith(".onnx"), f"{model_id}: {name} is not a graph"
    for name in entry["extra_files"]:
        assert name.endswith(".onnx_data"), \
            f"{model_id}: {name} is not external weight data"
    # int8 entries must point at int8 graphs; fp32 entries must not.
    is_int8 = entry["precision"] == "int8"
    for name in entry["graphs"].values():
        assert name.startswith("int8/") == is_int8, \
            f"{model_id}: {name} does not match precision {entry['precision']}"


@pytest.mark.parametrize("model_id", ONNX_TRANSLATE)
def test_translate_entry_carries_side_files_its_tokenizer_needs(model_id):
    entry = TRANSLATE[model_id]
    side = entry["side_files"]
    required = {
        "marian": {"source_spm", "target_spm", "vocab", "config"},
        "m2m100": {"spm", "config", "special_tokens_map", "vocab"},
        "nllb": {"spm", "config", "special_tokens_map"},
        "madlad": {"spm", "config"},
        "t5-prefix": {"config", "tokenizer_config"},
        "indictrans2": {"spm_src", "spm_tgt", "dict_src", "dict_tgt", "config"},
        "opennmt-bpe": {"vocab", "config", "bpe_code"},
        "pegasus-fast": {"tokenizer_json", "config"},
        "t5-fast": {"tokenizer_json", "config", "tokenizer_config"},
        "mbart": {"spm", "config", "special_tokens_map"},
        "causal-lm": {"tokenizer_json", "config", "tokenizer_config"},
    }[entry["arch"]]
    assert required <= set(side), \
        f"{model_id} ({entry['arch']}) is missing {required - set(side)}"

    if entry["arch"] == "t5-prefix":
        # Two shapes, and neither half is optional. `added_tokens` goes with
        # the SentencePiece model because the model does not hold the
        # cuneiform signs: reading one without the other turns every sign in
        # the input into <unk> and nothing raises. A `tokenizer.json` carries
        # both, and is the only vocabulary some exports have.
        assert "tokenizer_json" in side or {"spm", "added_tokens"} <= set(side), \
            (f"{model_id} has neither a tokenizer.json nor a complete "
             f"spiece.model + added_tokens.json pair: {sorted(side)}")


@pytest.mark.parametrize("model_id", sorted(LID))
def test_lid_entry_is_complete(model_id):
    entry = LID[model_id]
    for key in ("model_id", "hf_repo", "onnx_file", "side_files", "license",
                "engine", "num_labels", "size_mb", "precision"):
        assert key in entry, f"{model_id} is missing {key!r}"
    assert entry["license"].strip()
    assert entry["onnx_file"].endswith(".onnx")
    assert entry["num_labels"] > 0
    assert entry["size_mb"] > 0
    required = {
        "fasttext-onnx": {"vocab", "labels", "config"},
        "transformer-onnx": {"tokenizer_json", "config"},
    }[entry["engine"]]
    assert required <= set(entry["side_files"])
    if entry["engine"] == "fasttext-onnx":
        assert entry["loss"] in ("softmax", "hs")


def test_every_entry_declares_exactly_one_kind_of_coverage():
    """A model is a pair, an any-to-any set, or a directional set - never
    zero of those and never more than one."""
    for model_id, entry in TRANSLATE.items():
        has_pair = "pair" in entry
        has_set = bool(entry.get("languages"))
        has_directional = bool(entry.get("src_languages") or entry.get("tgt_languages"))
        kinds = sum((has_pair, has_set, has_directional))
        assert kinds == 1, (
            f"{model_id} declares {kinds} kinds of coverage "
            f"(pair={has_pair}, languages={has_set}, directional={has_directional})")


def test_directional_entries_declare_both_sides():
    """A one-directional covering-set model needs both a source and a target set."""
    for model_id, entry in TRANSLATE.items():
        if "src_languages" in entry or "tgt_languages" in entry:
            assert entry.get("src_languages"), f"{model_id} has no src_languages"
            assert entry.get("tgt_languages"), f"{model_id} has no tgt_languages"


# ---------------------------------------------------------------------------
# Coverage claims vs what the architecture can serve
# ---------------------------------------------------------------------------

def test_no_m2m100_entry_claims_basque():
    """M2M100 has no Basque. Any entry claiming `eu` would silently mis-route.

    The claim is checked after BCP-47 normalisation, because the registry
    stores the model's own codes and the router works in normalised tags -
    a bug that only appears on one side of that conversion is still a bug.
    """
    for model_id, entry in TRANSLATE.items():
        if entry["arch"] != "m2m100":
            continue
        claimed = {normalize_tag(code) for code in entry.get("languages", ())}
        if "pair" in entry:
            claimed |= {normalize_tag(code) for code in entry["pair"]}
        assert M2M100_HAS_NO_BASQUE not in claimed, (
            f"{model_id} is m2m100 and claims Basque; M2M100 cannot translate "
            f"it and the router would pick this model over opus-mt-*-eu")


def test_basque_is_served_only_by_models_that_actually_have_it():
    """Whatever claims `eu` must be a model that actually ships it, never M2M100."""
    for model_id, entry in TRANSLATE.items():
        endpoints = {normalize_tag(c) for c in entry.get("pair", ())}
        endpoints |= {normalize_tag(c) for c in entry.get("languages", ())}
        if "eu" in endpoints:
            assert entry["arch"] in ("marian", "nllb", "madlad", "pegasus-fast",
                                     "causal-lm"), \
                f"{model_id} claims Basque with arch {entry['arch']}"


def test_multi_target_group_models_record_their_target_token():
    """opus-mt group models pick the wrong language without a prefix token.

    ``opus-mt-en-pl-onnx`` is an export of ``opus-mt-en-sla``, which serves
    several Slavic languages from one decoder. Without ``>>pol<<`` on the
    input it answers in whichever it likes. If the registry ever lists such an
    entry without the token, translation is silently wrong.
    """
    for model_id, entry in TRANSLATE.items():
        base = entry.get("base_model", "")
        if not base or entry["arch"] != "marian" or not entry.get("pair"):
            # A group model has no pair to compare against: it covers the
            # whole family and carries a `target_token_template` instead. See
            # `test_group_models_carry_a_target_token_template` below.
            continue
        stem = base.split("/")[-1]
        for prefix in ("opus-mt-", "tc-big-"):
            if stem.startswith(prefix):
                stem = stem[len(prefix):]
        parts = stem.split("-")
        if len(parts) != 2:
            continue
        _, base_tgt = parts
        if base_tgt != entry["native_codes"][entry["pair"][1]]:
            token = entry.get("target_token", "")
            assert token.startswith(">>") and token.endswith("<<"), (
                f"{model_id} exports {base} but targets {entry['pair'][1]}; "
                f"it needs a target_token and has {token!r}")


def test_group_models_carry_a_target_token_template():
    """A Marian entry with no pair must be able to name its target.

    ``opus-mt-itc-itc`` serves any Italic language from one decoder and picks
    which one from a ``>>ita<<`` prefix token. An entry with neither a pair
    nor a way to build that token cannot select a target at all, and answers
    fluently in the wrong language rather than raising.

    ``opus-mt-tc-big-cat_oci_spa-en`` is the one genuine exception: many
    sources, one fixed target, no ``>>xxx<<`` token in its vocabulary at all
    (verified by hand - see ``_KNOWN_UNRESOLVED_GROUP_MODELS`` in
    ``scripts/sync_registry.py``), so there is nothing to disambiguate and no
    template is needed. It is recognised the same way
    ``entry_runnability`` recognises it: no ``pair``, and exactly one
    selectable target.
    """
    for model_id, entry in TRANSLATE.items():
        if entry["arch"] != "marian" or entry.get("pair"):
            continue
        targets = entry.get("tgt_languages") if entry.get("tgt_languages") is not None \
            else entry.get("languages")
        if isinstance(targets, list) and len(targets) == 1:
            continue
        template = entry.get("target_token_template", "")
        assert "{code}" in template, (
            f"{model_id} is a multi-target Marian model with no "
            f"target_token_template")
        # A directional group model (`opus-mt-tc-big-en-zle`: English -> the
        # six East-Slavic codes its vocabulary carries a token for) states its
        # targets in `tgt_languages`; an any-to-any one states them in
        # `languages`. Either way, every target has to build a token.
        for tag in targets:
            native = entry["native_codes"][tag]
            assert template.format(code=native)


def test_target_tokens_are_only_set_where_they_are_needed():
    for model_id, entry in TRANSLATE.items():
        if "target_token" not in entry:
            continue
        assert entry["arch"] == "marian", \
            f"{model_id} sets target_token but is {entry['arch']}"


# ---------------------------------------------------------------------------
# The 19 models excluded for an architecture/tokenizer mismatch, now resolved
# ---------------------------------------------------------------------------

#: The 14 `aina-translator-ca-*` pairs: tagged `model_type: m2m_100` but
#: actually ship a dual Marian tokenizer (`source.spm` + `target.spm` +
#: `vocab.json`). See `_arch()` in scripts/sync_registry.py.
_AINA_MARIAN_PAIRS = (
    "aina-translator-ca-de", "aina-translator-ca-en", "aina-translator-ca-es",
    "aina-translator-ca-fr", "aina-translator-ca-it", "aina-translator-ca-pt",
    "aina-translator-de-ca", "aina-translator-en-ca", "aina-translator-es-ca",
    "aina-translator-eu-ca", "aina-translator-fr-ca", "aina-translator-gl-ca",
    "aina-translator-it-ca", "aina-translator-pt-ca",
)

#: Softcatalà's two exports: tagged `model_type: pegasus` but ship a
#: `tokenizers`-library `tokenizer.json` instead of an OpenNMT BPE vocab.
_SOFTCATALA_PEGASUS_FAST = ("translate-eus-cat", "translate-oci-cat")

#: The 3 `opus-mt-tc-big-*` group models: underscore-joined macro-language
#: names (`cat_oci_spa`) or a family/collection code (`itc`) that the repo
#: name's own `xx-yy` shape hides real per-checkpoint coverage behind.
_OPUS_MT_TC_BIG_GROUP_MODELS = (
    "opus-mt-tc-big-cat_oci_spa-en",
    "opus-mt-tc-big-en-cat_oci_spa",
    "opus-mt-tc-big-itc-itc",
)


@pytest.mark.parametrize("model_id", _AINA_MARIAN_PAIRS)
def test_aina_pairs_are_registered_as_marian(model_id):
    assert model_id in TRANSLATE, f"{model_id} is still unregistered"
    assert TRANSLATE[model_id]["arch"] == "marian"
    assert "source_spm" in TRANSLATE[model_id]["side_files"]
    assert "target_spm" in TRANSLATE[model_id]["side_files"]


@pytest.mark.parametrize("model_id", _SOFTCATALA_PEGASUS_FAST)
def test_softcatala_exports_are_registered_as_pegasus_fast(model_id):
    assert model_id in TRANSLATE, f"{model_id} is still unregistered"
    assert TRANSLATE[model_id]["arch"] == "pegasus-fast"
    assert "tokenizer_json" in TRANSLATE[model_id]["side_files"]


@pytest.mark.parametrize("model_id", _OPUS_MT_TC_BIG_GROUP_MODELS)
def test_opus_mt_tc_big_group_models_are_registered(model_id):
    assert model_id in TRANSLATE, f"{model_id} is still unregistered"
    entry = TRANSLATE[model_id]
    assert entry["arch"] == "marian"
    assert not entry.get("pair"), (
        f"{model_id} is a group model; it must not be registered as a "
        f"single dedicated pair")
    # Every one of these needs *some* way to name its target: either a
    # multi-target token template, or (the one no-token exception) exactly
    # one fixed target.
    template = entry.get("target_token_template", "")
    single_fixed_target = (isinstance(entry.get("tgt_languages"), list)
                           and len(entry["tgt_languages"]) == 1)
    assert "{code}" in template or single_fixed_target, (
        f"{model_id} can select neither a token-based target nor a single "
        f"fixed one")


def test_opus_mt_tc_big_itc_itc_excludes_the_unverified_kea_token():
    """`kea` (Kabuverdianu) has a real `>>kea<<` vocab token but a real
    translation into it came back as fluent Spanish, not Kabuverdianu -
    confirmed with GlotLID. Registering it would repeat the MADLAD failure
    mode this project already fixed once.
    """
    entry = TRANSLATE.get("opus-mt-tc-big-itc-itc")
    if entry is None:
        pytest.skip("opus-mt-tc-big-itc-itc is not registered")
    assert "kea" not in entry["languages"]


def test_opus_mt_tc_big_cat_oci_spa_en_is_directional_not_multi_target():
    """No `>>xxx<<` token in this checkpoint's vocabulary at all: many
    sources, one fixed target, nothing to disambiguate."""
    entry = TRANSLATE.get("opus-mt-tc-big-cat_oci_spa-en")
    if entry is None:
        pytest.skip("opus-mt-tc-big-cat_oci_spa-en is not registered")
    assert entry.get("src_languages") and entry.get("tgt_languages") == ["en"]
    assert "target_token_template" not in entry


#: Two more many-source/one-fixed-target group models, found by a live
#: registry audit after the three above were resolved: same shape as
#: `opus-mt-tc-big-cat_oci_spa-en`, but reached through `_marian_pair`'s
#: `GroupModel` path (their family code - `gmq` Scandinavian, `zle`
#: East-Slavic - IS a recognised ISO 639-5 collection, unlike `cat_oci_spa`),
#: not the underscore-joined-name special case. Both resolve through the same
#: `_marian_group_entry` with no per-repo code.
_DIRECTIONAL_GROUP_MODELS_NO_TOKEN = ("opus-mt-gmq-en", "opus-mt-tc-big-zle-en")


@pytest.mark.parametrize("model_id", _DIRECTIONAL_GROUP_MODELS_NO_TOKEN)
def test_directional_group_models_with_no_token_are_registered(model_id):
    """A group model whose vocabulary has zero `>>xxx<<` tokens is not
    broken - it is many-to-one, with nothing to disambiguate. Generalises
    the `cat_oci_spa-en` case rather than special-casing it alone."""
    assert model_id in TRANSLATE, f"{model_id} is still unregistered"
    entry = TRANSLATE[model_id]
    assert entry["arch"] == "marian"
    assert not entry.get("pair")
    assert entry.get("tgt_languages") == ["en"]
    assert entry.get("src_languages")
    assert "target_token_template" not in entry


def test_m2m100_en_hau_finetune_is_registered_as_a_bilingual_pair():
    """Same shape as the other Masakhane m2m100_418M_*_rel_news_ft
    fine-tunes already in BILINGUAL_FINETUNES: card names exactly en/ha,
    and the export's own generation_config.json bakes in forced_bos_token_id
    - so no per-call target token is needed, same as its siblings."""
    entry = TRANSLATE.get("m2m100_418M_en_hau_rel_news_ft")
    if entry is None:
        pytest.skip("m2m100_418M_en_hau_rel_news_ft is not registered")
    assert entry["arch"] == "m2m100"
    assert entry["pair"] == ["en", "ha"]


# ---------------------------------------------------------------------------
# Unit tests for the arch-detection logic itself
# ---------------------------------------------------------------------------

def test_arch_prefers_dual_spm_over_model_type():
    """A dual source.spm/target.spm/vocab.json is Marian, whatever
    `config.model_type` claims - the exact `aina-translator-ca-*` mismatch."""
    detail = {"config": {"model_type": "m2m_100"}}
    files = {"source.spm": 1, "target.spm": 1, "vocab.json": 1}
    assert sync_registry._arch(detail, files) == "marian"


def test_arch_still_reads_m2m100_without_dual_spm():
    """A real M2M100 export (single merged sentencepiece.bpe.model, no
    source.spm/target.spm) must not be reclassified as Marian."""
    detail = {"config": {"model_type": "m2m_100"}}
    files = {"sentencepiece.bpe.model": 1, "vocab.json": 1}
    assert sync_registry._arch(detail, files) == "m2m100"


def test_arch_still_reads_nllb_without_vocab_json():
    detail = {"config": {"model_type": "m2m_100"}}
    files = {"sentencepiece.bpe.model": 1}
    assert sync_registry._arch(detail, files) == "nllb"


def test_arch_reads_mbart_rather_than_nllb():
    """mBART ships NLLB's file shape; only `model_type` tells them apart."""
    detail = {"config": {"model_type": "mbart"}}
    files = {"sentencepiece.bpe.model": 1, "special_tokens_map.json": 1}
    assert sync_registry._arch(detail, files) == "mbart"


def test_mbart_native_codes_match_the_language_subtag(monkeypatch):
    tokens = ["ar_AR", "en_XX", "es_XX", "vi_VN", "zh_CN"]
    monkeypatch.setattr(sync_registry, "raw_file", lambda repo, path: json.dumps(
        {"additional_special_tokens": tokens}))
    files = {"special_tokens_map.json": 1}
    assert sync_registry._mbart_native_codes("x/y", files, ["vi", "en"]) == \
        {"en": "en_XX", "vi": "vi_VN"}
    with pytest.raises(sync_registry.SkipRepo):
        sync_registry._mbart_native_codes("x/y", files, ["vi", "pt"])


def test_arch_reads_pegasus_fast_from_tokenizer_json():
    """`model_type: pegasus` with a tokenizers-library tokenizer.json (no
    OpenNMT BPE vocab file) is Softcatalà's shape, not ProxectoNos'."""
    detail = {"config": {"model_type": "pegasus"}}
    files = {"tokenizer.json": 1}
    assert sync_registry._arch(detail, files) == "pegasus-fast"


def test_arch_still_reads_opennmt_bpe_variants():
    detail = {"config": {"model_type": "pegasus"}}
    assert sync_registry._arch(detail, {"onmt_vocab.json": 1}) == "opennmt-bpe"
    assert sync_registry._arch(detail, {"nos_vocab.json": 1}) == "opennmt-bpe"


def test_arch_refuses_unrecognised_pegasus_tokenizer_shape():
    detail = {"config": {"model_type": "pegasus"}}
    with pytest.raises(sync_registry.SkipRepo):
        sync_registry._arch(detail, {})


def test_marian_special_tokens_reads_both_json_shapes(tmp_path):
    """Standard opus-mt spells special tokens as plain strings; the
    `aina-translator-ca-*` family (a `tokenizers`-library export) wraps each
    in an object. Both have to be read the same way."""
    from linguonnx.translate.tokenizers import _marian_special_tokens

    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps({"eos_token": "</s>", "pad_token": "<pad>",
                                "unk_token": "<unk>"}))
    assert sync_registry  # keep the module import used (silence linters)
    assert _marian_special_tokens(flat) == {
        "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({
        "eos_token": {"content": "</s>"},
        "pad_token": {"content": "<blank>"},
        "unk_token": {"content": "<unk>"},
    }))
    assert _marian_special_tokens(wrapped) == {
        "eos_token": "</s>", "pad_token": "<blank>", "unk_token": "<unk>"}

    assert _marian_special_tokens(None) == {}


# ---------------------------------------------------------------------------
# Routing smoke tests - no weights are downloaded, routing is pure JSON
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def translator():
    """The default graph: int8, no non-commercial models. Lazy - nothing is downloaded."""
    return load_translator()


@pytest.mark.parametrize("src,tgt", [
    ("en", "pt"), ("pt", "eu"), ("gl", "ca"),
    # `en -> hi` alone dodges a whole class of bug: Hindi has a dedicated
    # opus-mt model, so it resolves even when every Indic-only model is
    # unroutable. The rest of the Indic set has no such cover.
    ("en", "hi"), ("en", "kn"), ("en", "ta"), ("en", "ur"), ("en", "gu"),
    ("en", "mr"), ("en", "ml"), ("en", "te"), ("en", "pa"),
    ("hi", "en"), ("ta", "en"), ("hi", "ta"),
])
def test_pair_resolves(translator, src, tgt):
    route = translator.route(src, tgt)
    assert route.hops, f"{src}->{tgt} produced an empty route"
    assert route.hops[0].src == src
    assert route.hops[-1].tgt == tgt


def test_pt_to_eu_never_routes_through_a_model_without_basque(translator):
    """The Basque leg must land on a model that has Basque, at every hop.

    A route may legitimately pivot (pt -> es -> eu); what it may not do is put
    `eu` on a hop served by M2M100, which does not know the language.
    """
    for route in translator.routes("pt", "eu"):
        for hop in route.hops:
            if "eu" in (hop.src, hop.tgt):
                entry = TRANSLATE[hop.model_id]
                assert entry["arch"] != "m2m100", (
                    f"route {route} puts Basque on {hop.model_id}, which is "
                    f"M2M100 and has no Basque")


def test_default_graph_has_no_noncommercial_model(translator):
    """Non-commercial models are available but never silently in the default."""
    for model_id, entry in translator.models.items():
        assert entry["license_tier"] != "non-commercial", (
            f"{model_id} is {entry['license']} and is in the default graph")


def test_noncommercial_models_exist_but_are_opt_in():
    tiers = {e["license_tier"] for e in TRANSLATE.values()}
    assert "non-commercial" in tiers, "NLLB should still be in the registry"
    opt_in = load_translator(include_noncommercial=True)
    assert len(opt_in.models) > len(load_translator().models)


def test_pt_to_mwl_resolves_in_one_hop(translator, monkeypatch):
    """Mirandese: a wrong coverage claim would silently drop it.

    The dedicated rule-based `pt2mirandese` serves the pair when its package
    is installed. Without it, two models still carry `mwl`: MADLAD, and
    `opus-mt-itc-itc`, which registers its real 16-language token set rather
    than `pair: ["itc", "itc"]`, a family no caller can ask for. It wins on
    cost (165 MB int8 against MADLAD's 4945 MB).
    """
    route = translator.route("pt-PT", "mwl")
    assert route.model_ids == ("pt2mirandese",)

    monkeypatch.setitem(sys.modules, "pt2mirandese", None)
    _registry_runnability.cache_clear()
    try:
        route = load_translator().route("pt", "mwl")
    finally:
        _registry_runnability.cache_clear()
    assert route.n_hops == 1
    assert route.hops[-1].model_id.startswith(
        ("madlad400-3b-mt", "opus-mt-itc-itc"))


def test_pt_to_kea_resolves_via_nllb():
    """Kabuverdianu: NLLB-only, and only reachable opted in (CC-BY-NC-4.0)."""
    translator = load_translator(include_noncommercial=True)
    route = translator.route("pt", "kea")
    assert route.hops[-1].model_id.startswith("nllb-600M")


def test_en_to_an_resolves_aragonese(translator):
    route = translator.route("en", "an")
    assert route.hops[-1].tgt == "an"


def test_hi_to_ta_resolves_direct(translator):
    """Hindi -> Tamil must not detour through English.

    It used to assert the hop was ``indictrans2-indic-indic``. IndicTrans2 has
    no inference pipeline here, so the registry marks it unrunnable and the
    router now serves the pair from a model that runs. What must hold either
    way is that one model does the pair, rather than a pivot through English
    compounding the error twice.
    """
    route = translator.route("hi", "ta")
    assert route.n_hops == 1, route
    assert TRANSLATE[route.hops[0].model_id].get("runnable") is not False


# ---------------------------------------------------------------------------
# Runnability: what is routed has to be what can be executed
# ---------------------------------------------------------------------------

#: Every architecture `linguonnx.translate.preprocess` registers a pipeline
#: for. Kept as a literal set rather than read from the registry, so that
#: adding an entry for an architecture nobody wrote a pipeline for fails here.
RUNNABLE_ARCHS = {"marian", "m2m100", "nllb", "madlad", "t5-prefix",
                  "indictrans2", "opennmt-bpe", "pegasus-fast", "t5-fast",
                  "mbart", "causal-lm"}


@pytest.mark.parametrize("model_id", sorted(TRANSLATE))
def test_unrunnable_entries_say_why(model_id):
    entry = TRANSLATE[model_id]
    if entry.get("runnable") is False:
        assert entry.get("unrunnable_reason", "").strip(), \
            f"{model_id} is unrunnable with no reason recorded"
    else:
        assert "unrunnable_reason" not in entry


@pytest.mark.parametrize("model_id", ONNX_TRANSLATE)
def test_the_registry_flags_every_architecture_without_a_pipeline(model_id):
    """The flag and the pipeline registry have to agree.

    An entry whose architecture has no registered pipeline would be routable
    and would fail at the last possible moment, which is what the flag exists
    to prevent. The reverse is just as wrong: an architecture that *does* have
    a pipeline and is still flagged is a model the router refuses for no
    reason.
    """
    from linguonnx.translate.preprocess import pipeline_for

    entry = TRANSLATE[model_id]
    implemented = entry["arch"] in RUNNABLE_ARCHS
    if implemented:
        assert pipeline_for(entry["arch"]) is not None
    assert (entry.get("runnable") is not False) == implemented, (
        f"{model_id} is {entry['arch']} and its runnable flag disagrees with "
        f"what TranslationModel.translate implements")


@pytest.mark.parametrize("src,tgt", [
    ("en", "kn"), ("en", "as"), ("en", "mai"), ("en", "gu"), ("en", "mr"),
    ("en", "ta"), ("en", "te"), ("en", "ml"), ("en", "pa"), ("en", "ur"),
    ("en", "sd"), ("en", "ks"), ("en", "doi"), ("en", "brx"), ("en", "mni"),
    ("en", "sa"), ("en", "sat"), ("gl", "en"), ("en", "gl"), ("pt", "gl"),
])
def test_can_translate_never_promises_a_pair_translate_cannot_do(translator, src, tgt):
    """`can_translate` is asked *before* committing, so it must not lie.

    Every one of these pairs is claimed by a model with no inference pipeline.
    A `True` here followed by `NotImplementedError` two calls later is worse
    than a `False`, because the caller had asked.
    """
    if not translator.can_translate(src, tgt):
        # Refusing is always an honest answer; promising is what needs proof.
        with pytest.raises(NoRouteError):
            translator.route(src, tgt)
        return
    for hop in translator.route(src, tgt).hops:
        assert TRANSLATE[hop.model_id].get("runnable") is not False, (
            f"can_translate({src!r}, {tgt!r}) is True but the route runs "
            f"{hop.model_id}, which cannot be executed")


def test_available_languages_are_all_reachable_through_runnable_models(translator):
    """A language listed but served only by an unrunnable model is a lie too."""
    runnable = {normalize_tag(code)
                for model_id, entry in translator.models.items()
                if entry.get("runnable") is not False
                for code in (list(entry.get("languages", ()))
                             + list(entry.get("pair", ()))
                             + list(entry.get("src_languages") or ())
                             + list(entry.get("tgt_languages") or ()))}
    assert translator.available_languages <= runnable


def test_no_ranked_route_runs_a_model_that_cannot_be_executed(translator):
    for src, tgt in [("en", "ta"), ("hi", "ta"), ("en", "gl"), ("gl", "pt"),
                     ("en", "hi"), ("hi", "en")]:
        for route in translator.routes(src, tgt, limit=50):
            for hop in route.hops:
                assert TRANSLATE[hop.model_id].get("runnable") is not False, \
                    f"{route} runs {hop.model_id}, which cannot be executed"


def test_indictrans2_en_indic_never_serves_indic_to_english(translator):
    """en-indic is eng_Latn -> {indic}, one-way; the reverse must use indic-en."""
    model_id = next(m for m in TRANSLATE if m.startswith("indictrans2-en-indic"))
    entry = TRANSLATE[model_id]
    from linguonnx.translate.models import capability_from_entry

    cap = capability_from_entry(entry)
    assert cap.covers("en", "hi")
    assert not cap.covers("hi", "en")
    for route in translator.routes("hi", "en", limit=50):
        for hop in route.hops:
            assert not hop.model_id.startswith("indictrans2-en-indic"), (
                f"{route} runs {model_id} backwards")


def test_nos_coda_model_never_serves_its_reverse_direction(translator):
    """nos-coda_iacobus-en-gl is English -> Galician only, never gl -> en."""
    model_id = next(m for m in TRANSLATE if m.startswith("nos-coda_iacobus-en-gl"))
    entry = TRANSLATE[model_id]
    assert tuple(entry["pair"]) == ("en", "gl")
    for route in translator.routes("gl", "en", limit=50):
        for hop in route.hops:
            assert not hop.model_id.startswith("nos-coda_iacobus-en-gl"), (
                f"{route} runs {model_id} backwards")


def test_general_default_is_m2m100_418m_int8():
    """The default general-coverage model stays MIT-licensed and small."""
    entry = TRANSLATE["m2m100-418M-int8"]
    assert entry["license_tier"] == "permissive"
    assert entry["precision"] == "int8"
    assert entry["arch"] == "m2m100"


def test_glotlid_is_the_lid_default():
    from linguonnx.detect import DEFAULT_MODEL_ID

    assert DEFAULT_MODEL_ID.startswith("glotlid")
    assert LID[DEFAULT_MODEL_ID]["license"] == "Apache-2.0"


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def test_sync_script_is_executable_and_parses():
    result = subprocess.run([sys.executable, str(SYNC_SCRIPT), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.network
def test_committed_registry_matches_the_hub():
    """``--check`` is the CI guard: exit 0 only when the JSON is current
    AND every translate/lid repo on the Hub resolves into it.

    Both directions matter. A stale committed JSON (Hub moved, JSON did not)
    is a content diff and always failed here. A repo that Hub-side extraction
    silently skips on *every* run never shows up as a diff at all - generated
    and committed agree, both are missing it - so `--check` used to report
    "up to date" while 43 published models were absent from the registry.
    `sync_registry.py --check` now also fails when it skips a translate/lid
    repo that is not in its documented allowlist, which is what actually
    catches that direction.
    """
    result = subprocess.run([sys.executable, str(SYNC_SCRIPT), "--check"],
                            capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert result.returncode == 0, (
        "registry has drifted from the Hub, or a Hub model is being silently "
        "skipped outside the documented allowlist; re-run "
        f"scripts/sync_registry.py\n{result.stdout}\n{result.stderr}")


def test_registry_json_is_stable_and_sorted():
    """Sorted keys, or every regeneration makes a diff nobody can review."""
    for kind in ("translate", "lid"):
        path = REPO_ROOT / "linguonnx" / "model_index" / f"{kind}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert list(raw) == sorted(raw), f"{kind}.json entries are not sorted"
        for model_id, entry in raw.items():
            assert list(entry) == sorted(entry), \
                f"{kind}.json: keys of {model_id} are not sorted"


# --------------------------------------------------------------------------
# A Marian export whose vocab.json cannot spell its own source language
# --------------------------------------------------------------------------

class TestSeparateVocabularies:
    """`Helsinki-NLP/opus-mt-tc-big-en-ko` and `liv4ever-mt` were trained with
    separate source and target vocabularies.

    The en-ko base repo ships only the target (Korean) vocabulary as
    `vocab.json`: 21% of the pieces `source.spm` produces have an id, so the
    encoder reads English as `<unk>` and the decoder answers fluent Korean
    nonsense. `transformers` builds the same ids from the same files. The
    Linguonnx repo carries the source ids in `vocab.json` and the target ids
    in `target_vocab.json`, and the entry has to name both: decoding
    liv4ever-mt's output with `vocab.json` gives text in no language.
    """

    @pytest.mark.parametrize("model_id", ["opus-mt-en-ko", "opus-mt-en-ko-int8",
                                          "liv4ever-mt", "liv4ever-mt-int8"])
    def test_the_entry_names_the_target_vocabulary(self, model_id):
        registry = json.loads((REPO_ROOT / "linguonnx" / "model_index"
                               / "translate.json").read_text(encoding="utf-8"))
        side = registry[model_id]["side_files"]
        prefix = "int8/" if model_id.endswith("-int8") else ""
        assert (side["vocab"], side["target_vocab"]) == (
            prefix + "vocab.json", prefix + "target_vocab.json")

    def test_english_to_korean_routes(self):
        translator = load_translator()
        assert translator.route("en", "ko").hops


def _tiny_spm_blob(tmp_path, words, name):
    """A real SentencePiece model over ``words``, as serialized bytes."""
    spm = pytest.importorskip("sentencepiece")
    corpus = tmp_path / f"{name}.txt"
    corpus.write_text("\n".join(" ".join(words) for _ in range(80)),
                      encoding="utf-8")
    spm.SentencePieceTrainer.Train(
        input=str(corpus), model_prefix=str(tmp_path / name),
        vocab_size=32, hard_vocab_limit=False,
        character_coverage=1.0, pad_id=1, eos_id=2, unk_id=0, bos_id=-1)
    return (tmp_path / f"{name}.model").read_bytes()


def _pieces_of(blob):
    spm = pytest.importorskip("sentencepiece")
    processor = spm.SentencePieceProcessor()
    processor.LoadFromSerializedProto(blob)
    return [processor.IdToPiece(i) for i in range(processor.get_piece_size())]


class TestTheSourceCoverageFloorIsEnforced:
    """The check itself, on synthetic exports, with no network.

    Asserting the constant is 0.9 asserts nothing: replacing the call site
    with `pass` left the whole suite green. These feed the function a matched
    export and a mismatched one and assert what it *does*.
    """

    FILES = {"vocab.json": 1, "source.spm": 1}

    @pytest.fixture
    def sync(self):
        """One module instance per test: `SkipRepo` from two separate
        `exec_module` calls are two different classes, and `pytest.raises`
        would never match."""
        return _load_sync_registry()

    def _run(self, sync, monkeypatch, vocab_pieces, blob):
        monkeypatch.setattr(sync, "raw_file",
                            lambda repo_id, path: json.dumps(
                                {piece: i for i, piece in enumerate(vocab_pieces)}))
        sync._marian_source_coverage("Some/repo", self.FILES,
                                     fetch=lambda repo_id: blob)

    def test_a_matched_export_is_accepted(self, sync, monkeypatch, tmp_path):
        blob = _tiny_spm_blob(tmp_path, ["hello", "world", "doctor", "patient"],
                              "matched")
        self._run(sync, monkeypatch, _pieces_of(blob), blob)

    def test_an_export_whose_vocab_cannot_spell_its_source_is_refused(
            self, sync, monkeypatch, tmp_path):
        """`opus-mt-tc-big-en-ko` in miniature: the vocab is the other side."""
        blob = _tiny_spm_blob(tmp_path, ["hello", "world", "doctor", "patient"],
                              "source")
        other = _tiny_spm_blob(tmp_path, ["안녕", "세계", "의사", "환자"], "target")
        pieces = _pieces_of(blob)
        vocab = _pieces_of(other)
        coverage = len(set(pieces) & set(vocab)) / len(set(pieces))
        assert coverage < 0.5, f"the synthetic mismatch is not one: {coverage}"
        with pytest.raises(sync.SkipRepo) as err:
            self._run(sync, monkeypatch, vocab, blob)
        assert "source.spm" in str(err.value)

    def test_the_floor_is_the_line_that_is_actually_applied(
            self, sync, monkeypatch, tmp_path):
        """Just under the floor is refused; just over it is accepted.

        The floor is read from the module, so moving it moves both sides of
        this test together and neither assertion can rot into a tautology.
        """
        blob = _tiny_spm_blob(tmp_path, ["hello", "world", "doctor", "patient"],
                              "floor")
        pieces = sorted(set(_pieces_of(blob)))
        floor = sync._MARIAN_SOURCE_COVERAGE_FLOOR
        over = pieces[:len(pieces) - int(len(pieces) * (1 - floor) / 2)]
        assert len(over) / len(pieces) > floor
        self._run(sync, monkeypatch, over, blob)
        under = pieces[:int(len(pieces) * (floor - 0.05))]
        assert len(under) / len(pieces) < floor
        with pytest.raises(sync.SkipRepo):
            self._run(sync, monkeypatch, under, blob)

    def test_a_network_failure_is_a_skip_not_a_crashed_sync(
            self, sync, monkeypatch):
        """Every other failure mode here takes the SkipRepo path; so does this."""
        monkeypatch.setattr(sync, "raw_file",
                            lambda repo_id, path: json.dumps({"a": 0}))

        def _boom(repo_id):
            raise OSError("connection reset by peer")

        with pytest.raises(sync.SkipRepo) as err:
            sync._marian_source_coverage("Some/repo", self.FILES, fetch=_boom)
        assert "connection reset by peer" in str(err.value)

    def test_an_export_missing_a_side_file_is_left_to_the_other_checks(self, sync):
        """No `source.spm` in the listing is not this check's business."""
        sync._marian_source_coverage("Some/repo", {"vocab.json": 1},
                                     fetch=lambda repo_id: b"")


class TestTheEnKoCheckIsWiredIn:

    def test_the_generator_runs_the_check_for_every_marian_repo(self):
        """The mutation that stayed green: the call site itself."""
        source = SYNC_SCRIPT.read_text(encoding="utf-8")
        body = source[source.index("def translate_entries("):]
        assert "_marian_source_coverage(repo_id, files)" in body


class TestASyncCannotDestroyCuratedRegistryData:
    """A full sync must not silently undo hand-verified work.

    A crawl of the Hub can re-derive a file listing, a licence, a size, and
    the `>>xxx<<` tokens in a `vocab.json`. It cannot re-derive a chrF number
    measured against FLORES, or a caveat somebody found by reading 100
    translations. The registry holds both, in the same JSON, and a re-sync
    used to overwrite the second kind: `merge_preserving` only carried a
    human key across when the generator emitted *nothing* for it, and for 22
    entries it always emits a default `notes`. The measured caveats went back
    to "M2M100-418M fine-tune, Ghomala -> French." with nothing on stderr.

    These run the real `main()` offline against a temporary registry
    directory, with `build()` standing in for the crawl.
    """

    #: What the committed registry holds for one entry after two days of
    #: verification: a measurement, a caveat, a code mapping, group coverage,
    #: and a field nobody has taught the generator about yet.
    CURATED = {
        "model_id": "demo-mt",
        "hf_repo": "Linguonnx/demo-mt-onnx",
        "arch": "marian",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "precision": "fp32",
        "size_mb": 300,
        "graphs": {"encoder": "encoder_model.onnx"},
        "side_files": {"vocab": "vocab.json"},
        "extra_files": [],
        "src_languages": ["en"],
        "tgt_languages": ["da", "sv", "nb", "nn", "fo", "is"],
        "native_codes": {"da": "da", "en": "en", "fo": "fo", "is": "is", "nb": "nb",
                         "nn": "nn", "sv": "sv"},
        "notes": ("Demo group model. FLORES-200 re-measurement (n=100, chrF) "
                  "found it looping on 6 of 100 in-domain sentences."),
        "quality": {"chrf": 41.2, "corpus": "flores200", "metric": "chrf",
                    "mode": "beam4", "n": 100, "max_new_tokens": 256},
        "verified_by": "hand check, 2026-08",
        "language_flags": {
            "fo": {"reason": "answers in da", "evidence": "en->fo 'x' -> 'y'",
                   "detector": "glotlid=da", "date": "2026-08-10",
                   "method": "hand check", "side": "target"},
        },
    }

    #: The same entry as a fresh crawl sees it: a bigger download, and the
    #: generator's own default one-liner where the caveat lives.
    GENERATED = {
        "model_id": "demo-mt",
        "hf_repo": "Linguonnx/demo-mt-onnx",
        "arch": "marian",
        "license": "Apache-2.0",
        "license_tier": "permissive",
        "precision": "fp32",
        "size_mb": 311,
        "graphs": {"encoder": "encoder_model.onnx"},
        "side_files": {"vocab": "vocab.json"},
        "extra_files": [],
        "src_languages": ["en"],
        "tgt_languages": ["da", "sv", "nb", "nn", "fo", "is"],
        "native_codes": {"da": "da", "en": "en", "fo": "fo", "is": "is", "nb": "nb",
                         "nn": "nn", "sv": "sv"},
        "notes": "Demo group model.",
    }

    LID = {"lid-demo": {"model_id": "lid-demo", "hf_repo": "Linguonnx/x",
                        "onnx_file": "model.onnx", "engine": "fasttext-onnx",
                        "loss": "softmax", "num_labels": 3, "size_mb": 1,
                        "precision": "fp32", "license": "MIT",
                        "side_files": {"vocab": "vocab.txt"}}}

    @pytest.fixture
    def sync(self, tmp_path, monkeypatch):
        """A sync module pointed at a throwaway registry, with the crawl
        replaced by :attr:`GENERATED` so nothing touches the network."""
        module = _load_sync_registry()
        index = tmp_path / "model_index"
        index.mkdir()
        (index / "translate.json").write_text(
            json.dumps({"demo-mt": self.CURATED}, indent=2) + "\n",
            encoding="utf-8")
        (index / "lid.json").write_text(json.dumps(self.LID, indent=2) + "\n",
                                        encoding="utf-8")
        monkeypatch.setattr(module, "INDEX_DIR", index)
        monkeypatch.setattr(module, "CARD_LANGUAGES_PATH",
                            tmp_path / "hub_card_languages.json")
        monkeypatch.setattr(module, "REVISIONS_PATH",
                            tmp_path / "hub_revisions.json")
        monkeypatch.setattr(module, "build",
                            lambda: ({"demo-mt": dict(self.GENERATED)},
                                     dict(self.LID), [], {}))
        module._index = index
        return module

    def _resynced(self, sync):
        assert sync.main([]) == 0
        return json.loads((sync._index / "translate.json")
                          .read_text(encoding="utf-8"))["demo-mt"]

    def test_a_measured_quality_block_survives_a_resync(self, sync):
        assert self._resynced(sync)["quality"] == self.CURATED["quality"]

    def test_a_curated_note_survives_a_competing_generated_note(self, sync):
        """The 22-entry regression, in one assertion.

        The generator has a `notes` for this entry, so the old merge's
        "keep it only if the generator says nothing" rule never fired.
        """
        assert self._resynced(sync)["notes"] == self.CURATED["notes"]

    def test_a_curated_language_flag_survives_a_resync(self, sync):
        """The MADLAD/Chuvash case, in one assertion.

        `language_flags` says a model advertises a language and writes a
        different one. Nothing on the Hub records that - it comes from
        someone reading output - so a crawl that dropped it would leave the
        registry claiming coverage that does not work, which is the exact
        failure the field exists to record.
        """
        assert self._resynced(sync)["language_flags"] == \
            self.CURATED["language_flags"]

    def test_a_curated_language_flag_beats_a_generated_one(
            self, sync, monkeypatch, capsys):
        """Preservation that does not depend on the generator staying silent.

        Being absent from `GENERATED_KEYS` is enough *today*, because no
        crawl can produce a flag. That is a property of today's generator,
        not of the merge, and the `notes` regression is what happens when a
        field is protected only by the generator having nothing to say. This
        pins the stronger rule: even when the generator emits a competing
        value for the key, the curated flag wins and the disagreement is
        reported. Fails unless `language_flags` is in `HUMAN_OWNED_KEYS`.
        """
        monkeypatch.setattr(
            sync, "GENERATED_KEYS",
            sync.GENERATED_KEYS | {"language_flags"})
        guess = {"fo": {"reason": "guessed by a crawl", "side": "target"}}
        monkeypatch.setattr(
            sync, "build",
            lambda: ({"demo-mt": dict(self.GENERATED, language_flags=guess)},
                     dict(self.LID), [], {}))
        assert self._resynced(sync)["language_flags"] == \
            self.CURATED["language_flags"]
        assert "OVERRULED translate.json demo-mt: kept the committed " \
            "'language_flags'" in capsys.readouterr().err

    def test_a_field_the_generator_has_never_heard_of_survives(self, sync):
        """The reason this is an allow-list of *generated* keys.

        `verified_by` stands in for the next field somebody curates. Under a
        blocklist of human-owned keys it is deleted on the next crawl,
        because nobody thought to add it to the blocklist - which is a
        failure mode that repeats for every field ever added.
        """
        assert self._resynced(sync)["verified_by"] == "hand check, 2026-08"

    def test_derived_fields_still_update(self, sync):
        """The other half: a crawl that learns something has to be able to
        say it, or the registry freezes. `size_mb` is the generator's."""
        assert self._resynced(sync)["size_mb"] == 311

    def test_native_codes_and_group_coverage_come_back_byte_identical(self, sync):
        after = self._resynced(sync)
        assert after["native_codes"] == self.CURATED["native_codes"]
        assert after["tgt_languages"] == self.CURATED["tgt_languages"]
        assert after["src_languages"] == self.CURATED["src_languages"]

    def test_the_whole_entry_is_byte_identical_but_for_the_derived_field(
            self, sync):
        expected = dict(self.CURATED, size_mb=311)
        assert self._resynced(sync) == expected

    def test_check_refuses_a_merge_that_would_destroy_curated_content(
            self, sync, capsys):
        """`--check` used to compare the *merged* text with the committed
        file, so a clobbered note read as ordinary "content differs" drift.
        Restoring the old merge has to fail loudly, naming entry and field.
        """
        def _old_merge(existing, generated):
            merged = {}
            for model_id, entry in generated.items():
                previous = existing.get(model_id, {})
                kept = {k: v for k, v in previous.items()
                        if k in sync.HUMAN_OWNED_KEYS and k not in entry}
                combined = dict(entry)
                combined.update(kept)
                merged[model_id] = combined
            return merged, {}

        sync.merge_preserving = _old_merge
        assert sync.main(["--check"]) == 1
        err = capsys.readouterr().err
        assert "DESTROY" in err
        assert "demo-mt: notes" in err
        assert "demo-mt: verified_by" in err

    def test_an_overruled_generated_value_is_reported_not_hidden(
            self, sync, capsys):
        """A model card really can change upstream. Keeping the curated text
        is the safe default; staying quiet about the disagreement is not."""
        self._resynced(sync)
        err = capsys.readouterr().err
        assert "OVERRULED translate.json demo-mt: kept the committed 'notes'" \
            in err

    def test_a_preserved_undeclared_field_is_listed(self, sync, capsys):
        """DATA-007 inverted, not closed: a typo'd `note` or a field whose
        generator was deleted is now immortal instead of eaten. Listing is
        the fix; failing would contradict the rule itself."""
        self._resynced(sync)
        assert "CURATED translate.json demo-mt: 'verified_by'" \
            in capsys.readouterr().err


    def test_an_undeclared_generated_key_stops_the_sync(self, sync):
        """The allow-list only holds if adding a derived field is deliberate:
        an undeclared one would be indistinguishable from curated data and
        would silently stop updating.

        The fixture key is fictional on purpose. Using a *real* key the
        generator can emit would pin the crash in place as expected
        behaviour instead of catching it - see
        :meth:`test_repopulating_unrunnable_archs_does_not_abort_the_sync`.
        """
        sync.build = lambda: (
            {"demo-mt": dict(self.GENERATED, sprocket_count=3)},
            dict(self.LID), [], {})
        with pytest.raises(RuntimeError) as err:
            sync.main([])
        assert "sprocket_count" in str(err.value)
        assert "GENERATED_KEYS" in str(err.value)

    def test_every_key_the_generator_can_emit_is_declared(self):
        """`GENERATED_KEYS` has to cover the code, not just today's JSON.

        `runnable` and `unrunnable_reason` are written whenever
        `UNRUNNABLE_ARCHS` is non-empty. It is empty today, so no committed
        entry carries them and no crawl-based check can notice - but
        repopulating it is a one-line maintenance act, and an undeclared key
        aborts the sync after a 280-repo crawl has already rewritten
        `skipped.json`. This reads the assignments straight out of the
        source, so a new `entry[...] = ` in the generator cannot be added
        without either declaring the key or failing here.
        """
        source = SYNC_SCRIPT.read_text(encoding="utf-8")
        assigned = set(re.findall(r"""entry\[["'](\w+)["']\]\s*=""", source))
        assigned |= set(re.findall(r"""shared\[["'](\w+)["']\]\s*=""", source))
        undeclared = assigned - sync_registry.GENERATED_KEYS
        assert not undeclared, (
            f"the generator assigns {sorted(undeclared)} but GENERATED_KEYS "
            f"does not list them; the next sync would abort mid-run")

    def test_repopulating_unrunnable_archs_does_not_abort_the_sync(self, sync):
        """The documented maintenance act, end to end."""
        generated = dict(self.GENERATED, runnable=False,
                         unrunnable_reason="no pipeline yet")
        sync.build = lambda: ({"demo-mt": generated}, dict(self.LID), [], {})
        after = self._resynced(sync)
        assert after["runnable"] is False
        assert after["unrunnable_reason"] == "no pipeline yet"

    def test_a_landed_pipeline_drops_runnable_again(self, sync, tmp_path):
        """The removal half: emptying `UNRUNNABLE_ARCHS` has to clear both
        keys from every committed entry, or a shipped architecture stays
        marked unrunnable forever."""
        index = sync.INDEX_DIR
        entry = dict(self.CURATED, runnable=False,
                     unrunnable_reason="no pipeline yet")
        (index / "translate.json").write_text(
            json.dumps({"demo-mt": entry}, indent=2) + "\n", encoding="utf-8")
        after = self._resynced(sync)
        assert "runnable" not in after
        assert "unrunnable_reason" not in after
        assert after["quality"] == self.CURATED["quality"]


class TestAGroupModelNoteNamesTheRealDirection:
    """`notes` is where a caller learns which way a group model runs.

    `opus-mt-en-gmq` and `opus-mt-tc-big-en-zle` are English-source exports
    whose `>>xxx<<` tokens select the *target*. The generator described them
    as "many sources, one fixed target ('da')" while writing
    `src_languages: ["en"]` into the same entry - the note said the model was
    the reverse of what it is. Both entries had been corrected by hand, and
    both corrections were reverted by every sync.
    """

    ANY_TO_ANY = {"languages": ["it", "es", "fr"],
                  "target_token_template": ">>{code}<<"}
    ONE_TO_FAMILY = {"src_languages": ["en"],
                     "tgt_languages": ["da", "sv", "nb", "nn", "fo", "is"],
                     "target_token_template": ">>{code}<<"}
    MANY_TO_ONE = {"src_languages": ["be", "ru", "uk"], "tgt_languages": ["en"]}

    def test_an_english_source_group_model_names_english_as_the_source(self):
        note = sync_registry._marian_group_note("gmq", self.ONE_TO_FAMILY)
        assert "en -> the 6 languages" in note
        assert "Many sources" not in note

    def test_it_does_not_advertise_a_target_as_the_fixed_one(self):
        """The exact defect: `tgt_languages[0]` read out as "the fixed
        target" when it is one of six selectable targets."""
        note = sync_registry._marian_group_note("gmq", self.ONE_TO_FAMILY)
        assert "one fixed target" not in note
        assert "'da'" not in note

    def test_it_says_the_token_set_is_the_target_side(self):
        """Publishing the token set as a flat source list is what made the
        router offer `ru -> uk` on an English-only encoder."""
        note = sync_registry._marian_group_note("gmq", self.ONE_TO_FAMILY)
        assert "target* side only" in note

    def test_a_family_to_family_model_is_still_any_to_any(self):
        note = sync_registry._marian_group_note("itc", self.ANY_TO_ANY)
        assert "Any-to-any across the 3 languages" in note

    def test_a_tokenless_group_model_is_still_many_sources_one_target(self):
        """The third shape has to keep working: no `>>xxx<<` token at all
        means nothing needs disambiguating."""
        note = sync_registry._marian_group_note("zle", self.MANY_TO_ONE)
        assert "Many sources, one fixed target ('en')" in note

    def test_the_three_shapes_produce_three_different_notes(self):
        notes = {sync_registry._marian_group_note("x", shape)
                 for shape in (self.ANY_TO_ANY, self.ONE_TO_FAMILY,
                               self.MANY_TO_ONE)}
        assert len(notes) == 3

    def test_the_generator_actually_calls_it(self):
        """The mutation that stayed green until this class existed: deleting
        the whole branch left the suite byte-identical at 3341 passed."""
        source = SYNC_SCRIPT.read_text(encoding="utf-8")
        body = source[source.index("def translate_entries("):]
        assert "_marian_group_note(str(err), shared)" in body

    def test_the_committed_english_source_group_entries_agree_with_it(self):
        """The two entries this defect corrupted, as committed.

        Their notes were curated by hand and now outrank the generator, so
        nothing re-derives them - which is precisely why they need a test of
        their own rather than trusting the next sync to fix them.
        """
        for model_id in ("opus-mt-en-gmq", "opus-mt-tc-big-en-zle"):
            entry = TRANSLATE[model_id]
            assert entry["src_languages"] == ["en"]
            assert "one fixed target" not in entry["notes"], (
                f"{model_id} is an English-source group model described as "
                f"a many-source one")
            assert str(len(entry["tgt_languages"])) in entry["notes"]


class TestAnUpstreamCardRewriteStillReachesAReviewer:
    """The coverage a human-wins merge takes away, given back.

    Because a curated `notes` outranks the generator, the merged registry
    text stops changing when an upstream card is rewritten - so the
    `text == current` drift comparison sees nothing and `--check` returns 0.
    111 entries carry a committed `notes`; only 22 are measured caveats. The
    other 89 would be frozen, and a card rewritten to "deprecated, do not
    use" would never surface.

    So the value the generator *wanted* is committed alongside, in
    `<kind>_overruled.json`. The registry keeps the human's text; that file
    keeps the machine's, and a rewrite drifts it like anything else.
    """

    CURATED = TestASyncCannotDestroyCuratedRegistryData.CURATED
    GENERATED = TestASyncCannotDestroyCuratedRegistryData.GENERATED
    LID = TestASyncCannotDestroyCuratedRegistryData.LID

    @pytest.fixture
    def sync(self, tmp_path, monkeypatch):
        module = _load_sync_registry()
        index = tmp_path / "model_index"
        index.mkdir()
        (index / "translate.json").write_text(
            json.dumps({"demo-mt": self.CURATED}, indent=2) + "\n",
            encoding="utf-8")
        (index / "lid.json").write_text(json.dumps(self.LID, indent=2) + "\n",
                                        encoding="utf-8")
        monkeypatch.setattr(module, "INDEX_DIR", index)
        monkeypatch.setattr(module, "CARD_LANGUAGES_PATH",
                            tmp_path / "hub_card_languages.json")
        monkeypatch.setattr(module, "REVISIONS_PATH",
                            tmp_path / "hub_revisions.json")
        monkeypatch.setattr(module, "build",
                            lambda: ({"demo-mt": dict(self.GENERATED)},
                                     dict(self.LID), [], {}))
        module._index = index
        return module

    def _settle(self, sync):
        """One full run, so every side file matches the crawl it just saw."""
        assert sync.main([]) == 0
        assert sync.main(["--check"]) == 0, "a settled tree is not in sync"

    def test_a_settled_tree_checks_clean(self, sync):
        self._settle(sync)

    def test_the_generators_losing_value_is_committed(self, sync):
        sync.main([])
        overruled = json.loads(
            (sync._index / "translate_overruled.json").read_text())
        assert overruled == {"demo-mt": {"notes": self.GENERATED["notes"]}}

    def test_a_rewritten_upstream_card_fails_check(self, sync, capsys):
        """The exact hole: the curated note wins, the registry text does not
        move, and before this the run reported "in sync"."""
        self._settle(sync)
        rewritten = dict(self.GENERATED,
                         notes="UPSTREAM CARD REWRITTEN: deprecated, do not use.")
        sync.build = lambda: ({"demo-mt": rewritten}, dict(self.LID), [], {})

        assert sync.main(["--check"]) == 1
        assert "OVERRULED-DRIFT translate.json" in capsys.readouterr().err

    def test_the_curated_note_still_wins_while_the_rewrite_is_recorded(
            self, sync):
        self._settle(sync)
        rewritten = dict(self.GENERATED,
                         notes="UPSTREAM CARD REWRITTEN: deprecated, do not use.")
        sync.build = lambda: ({"demo-mt": rewritten}, dict(self.LID), [], {})
        sync.main([])

        registry = json.loads(
            (sync._index / "translate.json").read_text())["demo-mt"]
        overruled = json.loads(
            (sync._index / "translate_overruled.json").read_text())
        assert registry["notes"] == self.CURATED["notes"]
        assert overruled["demo-mt"]["notes"] == rewritten["notes"]

    def test_the_gate_is_clearable(self, sync):
        """Failing on the disagreement itself could never be cleared - a
        curated note differs from the generated one by definition. This one
        is cleared the normal way: run the sync, review, commit."""
        self._settle(sync)
        rewritten = dict(self.GENERATED, notes="UPSTREAM CARD REWRITTEN.")
        sync.build = lambda: ({"demo-mt": rewritten}, dict(self.LID), [], {})
        assert sync.main(["--check"]) == 1
        sync.main([])
        assert sync.main(["--check"]) == 0

    def test_an_unchanged_hub_does_not_churn_the_file(self, sync):
        self._settle(sync)
        before = (sync._index / "translate_overruled.json").read_text()
        sync.main([])
        assert (sync._index / "translate_overruled.json").read_text() == before


def test_arch_reads_t5_prefix_for_a_known_instruct_model():
    """A `model_type: t5` repo listed in `T5_PREFIX_MODELS` is an
    instruction-prefixed T5, not MADLAD.

    MADLAD and Thalesian's Akkadian models share `model_type: t5` and a lone
    `spiece.model`, so the file shape alone cannot tell them apart. Falling
    through to MADLAD gives the model `<2en>` - a piece absent from a 32k
    Akkadian vocabulary - instead of the sentence-shaped instruction it was
    trained on.
    """
    detail = {"config": {"model_type": "t5"}}
    files = {"spiece.model": 1}
    assert sync_registry._arch(detail, files, "AKK-60m") == "t5-prefix"


def test_arch_reads_t5_prefix_for_umt5():
    """UMT5 is a T5 variant nothing else in the registry maps; its per-layer
    relative bias is internal to the graph, so it tokenizes and decodes
    exactly like the `t5` checkpoints and shares their arch name."""
    detail = {"config": {"model_type": "umt5"}}
    assert sync_registry._arch(detail, {"spiece.model": 1}, "AKK_300m") == "t5-prefix"


def test_arch_still_reads_madlad_for_an_unknown_t5():
    """The t5 fan-out must not strand MADLAD: a `t5` repo that is not a known
    instruct model keeps its existing classification."""
    detail = {"config": {"model_type": "t5"}}
    assert sync_registry._arch(detail, {"spiece.model": 1}, "madlad400-3b-mt") == "madlad"
    assert sync_registry._arch(detail, {"spiece.model": 1}) == "madlad"


class TestARuleBasedEntrySurvivesAResync:
    """A rule-based translator is a Python package, not a Hub repo.

    The crawl never finds it, and `merge_preserving` drops every committed
    entry the generator does not produce. So the sync script itself has to
    emit the entry, and emit exactly what is committed, or the next sync
    deletes Barranquenho from the registry. These run the real `main()`
    offline, with `build()` standing in for a crawl that knows nothing about
    it.
    """

    CRAWLED = {"demo-mt": {
        "model_id": "demo-mt", "hf_repo": "Linguonnx/demo-mt-onnx",
        "arch": "marian", "license": "Apache-2.0",
        "license_tier": "permissive", "precision": "fp32", "size_mb": 300,
        "graphs": {"encoder": "encoder_model.onnx"},
        "side_files": {"vocab": "vocab.json"}, "extra_files": [],
        "pair": ["en", "pt"]}}

    @pytest.fixture
    def sync(self, tmp_path, monkeypatch):
        module = _load_sync_registry()
        index = tmp_path / "model_index"
        index.mkdir()
        (index / "translate.json").write_text(
            json.dumps(self.CRAWLED, indent=2) + "\n", encoding="utf-8")
        lid = TestASyncCannotDestroyCuratedRegistryData.LID
        (index / "lid.json").write_text(json.dumps(lid, indent=2) + "\n",
                                        encoding="utf-8")
        monkeypatch.setattr(module, "INDEX_DIR", index)
        monkeypatch.setattr(module, "CARD_LANGUAGES_PATH",
                            tmp_path / "hub_card_languages.json")
        monkeypatch.setattr(module, "REVISIONS_PATH",
                            tmp_path / "hub_revisions.json")
        monkeypatch.setattr(
            module, "build",
            lambda: ({k: dict(v) for k, v in self.CRAWLED.items()},
                     dict(lid), [], {}))
        module._index = index
        return module

    def _registry(self, sync):
        return json.loads((sync._index / "translate.json")
                          .read_text(encoding="utf-8"))

    def test_the_sync_writes_the_committed_barranquenho_entry(self, sync):
        assert sync.main([]) == 0
        assert self._registry(sync)["pt2barranquenho"] == \
            TRANSLATE["pt2barranquenho"]

    def test_a_second_sync_finds_no_drift(self, sync):
        assert sync.main([]) == 0
        first = (sync._index / "translate.json").read_text(encoding="utf-8")
        assert "pt2barranquenho" in json.loads(first)
        assert sync.main(["--check"]) == 0
        assert (sync._index / "translate.json").read_text(
            encoding="utf-8") == first

    def test_a_curated_field_on_the_entry_survives(self, sync):
        registry = self._registry(sync)
        registry["pt2barranquenho"] = dict(TRANSLATE["pt2barranquenho"],
                                           quality={"chrf_vs_ref": 50.0})
        (sync._index / "translate.json").write_text(
            json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        assert sync.main([]) == 0
        assert self._registry(sync)["pt2barranquenho"]["quality"] == \
            {"chrf_vs_ref": 50.0}


class TestFastTextLidExternalData:
    """A fastText export whose graph keeps its weights in ``<graph>_data``."""

    # Sizes of Linguonnx/lid218e-onnx on the Hub.
    FILES = {"lid218e.onnx": 474, "lid218e.onnx_data": 1_173_665_792,
             "lid218e.int8.onnx": 293_417_764, "lid218e_hash.py": 4_785,
             "vocab.txt": 1_370_564, "labels.json": 4_578, "config.json": 123}

    def test_size_and_extra_files_count_the_external_weights(self, monkeypatch):
        sync = _load_sync_registry()
        monkeypatch.setattr(sync, "raw_file", lambda repo_id, path: json.dumps(
            ["eng_Latn", "por_Latn"] if path == "labels.json"
            else {"loss": "softmax"}))
        detail = {"cardData": {"license": "cc-by-nc-4.0"},
                  "siblings": [{"rfilename": f, "size": n}
                               for f, n in self.FILES.items()]}
        entries = sync.lid_entries("Linguonnx/lid218e-onnx", detail, "")
        fp32, int8 = entries["lid218e"], entries["lid218e-int8"]
        # (474 + 1173665792 + 1370564 + 4578 + 123) / 1e6 = 1175.04
        assert fp32["size_mb"] == 1175
        assert fp32["extra_files"] == ["lid218e.onnx_data"]
        # (293417764 + 1370564 + 4578 + 123) / 1e6 = 294.79
        assert int8["size_mb"] == 295
        assert "extra_files" not in int8


class TestTransformerLidEntries:
    """`lid_entries` on a transformer sequence-classification export, offline."""

    FILES = {"model.onnx": 1_000_000_000, "model.int8.onnx": 250_000_000,
             "config.json": 10_000, "tokenizer.json": 30_000_000}
    CONFIG = {"architectures": ["XLMRobertaForSequenceClassification"],
              "model_type": "xlm-roberta",
              "problem_type": "single_label_classification",
              "id2label": {"0": "yor", "1": "hau", "2": "nan_lang"}}

    @pytest.fixture
    def sync(self):
        return _load_sync_registry()

    def _entries(self, sync, monkeypatch, name, config, license="apache-2.0"):
        monkeypatch.setattr(sync, "raw_file",
                            lambda repo_id, path: json.dumps(config))
        detail = {"cardData": {"license": license},
                  "siblings": [{"rfilename": f, "size": n}
                               for f, n in self.FILES.items()]}
        assert sync.classify(sync._files_of(detail)) == "lid"
        return sync.lid_entries(f"Linguonnx/{name}-onnx", detail, "")

    def test_both_precisions_are_registered_for_the_transformer_engine(
            self, sync, monkeypatch):
        entries = self._entries(sync, monkeypatch, "some-lid", self.CONFIG)
        assert sorted(entries) == ["some-lid", "some-lid-int8"]
        fp32, int8 = entries["some-lid"], entries["some-lid-int8"]
        assert fp32["engine"] == int8["engine"] == "transformer-onnx"
        assert fp32["onnx_file"] == "model.onnx"
        assert int8["onnx_file"] == "model.int8.onnx"
        assert fp32["side_files"] == {"tokenizer_json": "tokenizer.json",
                                      "config": "config.json"}
        assert fp32["num_labels"] == 3
        assert fp32["license"] == "Apache-2.0"
        assert fp32["size_mb"] == 1030
        assert "loss" not in fp32

    def test_a_classifier_whose_labels_are_not_languages_is_refused(
            self, sync, monkeypatch):
        config = dict(self.CONFIG, id2label={"0": "Cairo", "1": "Doha"})
        with pytest.raises(sync.SkipRepo, match="not language codes"):
            self._entries(sync, monkeypatch, "some-lid", config)

    def test_a_causal_lm_is_refused(self, sync, monkeypatch):
        config = {"architectures": ["GemmaForCausalLM"], "model_type": "gemma"}
        with pytest.raises(sync.SkipRepo, match="not a sequence classifier"):
            self._entries(sync, monkeypatch, "some-lm", config)

    def test_a_multi_label_head_is_refused(self, sync, monkeypatch):
        config = dict(self.CONFIG, problem_type="multi_label_classification")
        with pytest.raises(sync.SkipRepo, match="softmax"):
            self._entries(sync, monkeypatch, "some-lid", config)

    def test_afrolid_reads_its_licence_from_its_card(self, sync, monkeypatch):
        entries = self._entries(sync, monkeypatch, "afrolid_1.5", self.CONFIG,
                                license="apache-2.0")
        assert {e["license"] for e in entries.values()} == {"Apache-2.0"}
        assert all("Yoruba" in e["notes"] for e in entries.values())

    def test_marbert_is_refused_for_its_terms(self, sync, monkeypatch):
        with pytest.raises(sync.SkipRepo, match="exclusively for research"):
            self._entries(sync, monkeypatch,
                          "arabic-MARBERT-dialect-identification-city",
                          self.CONFIG, license="other")


class TestCompleteNativeCodes:
    """`complete_native_codes` writes BCP-47 codes and the full table."""

    def test_a_model_spelling_moves_into_the_table(self):
        entry = {"pair": ["spa_Latn", "arg_Latn"]}
        out = sync_registry.complete_native_codes("x", entry)
        assert out["pair"] == ["es", "an"]
        assert out["native_codes"] == {"an": "arg_Latn", "es": "spa_Latn"}

    def test_a_bcp47_code_maps_to_itself(self):
        out = sync_registry.complete_native_codes(
            "x", {"languages": ["en", "ns"]})
        assert out["languages"] == ["en", "nso"]
        assert out["native_codes"] == {"en": "en", "nso": "ns"}

    @pytest.mark.parametrize("code, tag", [("arn_Latn", "oc"), ("ns", "nso")])
    def test_a_model_spelling_becomes_the_language_it_means(self, code, tag):
        out = sync_registry.complete_native_codes(
            "x", {"languages": ["en", code]})
        assert out["languages"] == ["en", tag]
        assert out["native_codes"] == {"en": "en", tag: code}

    def test_a_curated_override_wins_over_the_extracted_spelling(self):
        entry = {"pair": ["bam", "fr"], "native_codes": {"bm": "sw"}}
        out = sync_registry.complete_native_codes("x", entry)
        assert out["pair"] == ["bm", "fr"]
        assert out["native_codes"] == {"bm": "sw", "fr": "fr"}

    def test_transcribed_directions_get_rows(self):
        entry = {"languages": ["en"], "directions": [["en", "tw"]],
                 "native_codes": {"tw": "twi_Latn"}}
        out = sync_registry.complete_native_codes("x", entry)
        assert out["native_codes"] == {"en": "en", "tw": "twi_Latn"}

    def test_two_spellings_of_one_tag_are_refused(self):
        with pytest.raises(ValueError, match="spelled both"):
            sync_registry.complete_native_codes(
                "x", {"languages": ["tl", "fil"]})

    def test_a_row_for_an_unrouted_tag_is_refused(self):
        with pytest.raises(ValueError, match="does not route"):
            sync_registry.complete_native_codes(
                "x", {"pair": ["en", "fr"], "native_codes": {"de": "deu"}})

    def test_a_transcribed_model_spelling_is_refused(self):
        with pytest.raises(ValueError, match="not BCP-47"):
            sync_registry.complete_native_codes(
                "x", {"languages": ["en"], "directions": [["en", "twi_Latn"]]})

    def test_the_committed_registry_is_already_complete(self):
        for model_id, entry in model_manager.list_models(
                kind="translate").items():
            assert sync_registry.complete_native_codes(model_id, entry) \
                == entry, model_id
