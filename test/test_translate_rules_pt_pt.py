"""The last step of a pt-PT request: ``desacordo_ortografico.convert_vocabulary``.

Offline against the committed registry. The package comes from the ``rules``
extra, which the ``test`` extra pulls in.
"""

import sys

import pytest
from desacordo_ortografico import convert, convert_grammar, convert_vocabulary

from linguonnx.model_manager import list_models
from linguonnx.translate import load_translator
from linguonnx.translate.graph import NoRouteError, _registry_runnability
from linguonnx.translate.models import capability_from_entry

MODEL = "desacordo-pt-PT"
LINES = ["O usuário abriu a tela.", "", "  Tomei café da manhã às sete."]


@pytest.fixture
def without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "desacordo_ortografico", None)
    _registry_runnability.cache_clear()
    yield
    _registry_runnability.cache_clear()


def test_the_registry_declares_one_pt_to_pt_pt_edge():
    capability = capability_from_entry(list_models(kind="translate")[MODEL])
    assert capability.arch == "rules"
    assert capability.pair == ("pt", "pt-PT")
    assert not capability.covers("pt-PT", "pt")
    assert (capability.license, capability.license_tier, capability.size_mb) \
        == ("Apache-2.0", "permissive", 0)


def test_the_output_is_the_converter_output_line_by_line():
    out, route = load_translator().translate("\n".join(LINES), "pt", "pt-PT",
                                             return_route=True)
    assert out == "O utilizador abriu o ecrã.\n\n  Tomei pequeno-almoço às sete."
    assert out == "\n".join(convert_vocabulary(line, "pt-BR", "pt-PT") if line else line
                            for line in LINES)
    assert route.model_ids == (MODEL,)


@pytest.mark.parametrize("src, first", [("en", "opus-mt-en-pt-int8"),
                                        ("es", "nos-coda_iacobus-es-pt-int8")])
def test_a_pt_pt_request_ends_with_the_converter(src, first):
    route = load_translator().route(src, "pt-PT")
    assert [(h.model_id, h.src, h.tgt) for h in route.hops] == [
        (first, src, "pt"), (MODEL, "pt", "pt-PT")]


@pytest.mark.parametrize("tgt", ["pt", "pt-BR", "pt-AO"])
def test_other_portuguese_targets_do_not_use_the_converter(tgt):
    assert load_translator().route("en", tgt).model_ids == ("opus-mt-en-pt-int8",)


@pytest.mark.parametrize("tgt", ["en", "mwl"])
def test_a_pt_pt_source_routes_as_portuguese(tgt):
    route = load_translator().route("pt-PT", tgt)
    assert (route.hops[0].src, MODEL in route.model_ids) == ("pt", False)


@pytest.mark.parametrize("line", [
    "Olá {usuário}, abra a {tela} com o rato.",
    "Abra a {{tela}} agora.",
    "Veja https://exemplo.com/usuario/tela?mouse=1 hoje.",
    "Email: usuario@tela.com.br",
    "Mickey Mouse",
])
def test_slots_addresses_and_names_pass_through(line):
    assert load_translator().translate(line, "pt", "pt-PT") == line


def test_the_words_around_a_slot_are_converted():
    assert load_translator().translate("Olá {usuário}, abra a {tela} com o mouse.", "pt", "pt-PT") \
        == "Olá {usuário}, abra a {tela} com o rato."


def test_the_converter_is_outside_the_hop_count():
    tx = load_translator()
    assert tx.route("en", "pt-PT", max_hops=1).model_ids \
        == ("opus-mt-en-pt-int8", MODEL)


@pytest.mark.parametrize("src", ["af", "de", "fr", "sw", "ja"])
@pytest.mark.parametrize("prefer", ["fewest_hops", "dedicated"])
def test_a_pt_pt_route_is_the_pt_route_plus_the_converter(src, prefer):
    tx = load_translator()
    to_pt = tx.route(src, "pt", prefer=prefer)
    assert tx.route(src, "pt-PT", prefer=prefer).model_ids == to_pt.model_ids + (MODEL,)


def test_every_listed_route_ends_with_the_converter():
    listed = load_translator().graph.routes("en", "pt-PT")
    assert [r.model_ids for r in listed] == [
        r.model_ids + (MODEL,) for r in load_translator().graph.routes("en", "pt")]


def test_without_the_package_pt_pt_routes_as_before(without_package):
    assert load_translator().route("en", "pt-PT").model_ids == ("opus-mt-en-pt-int8",)


def test_without_the_package_a_pinned_model_names_the_extra(without_package):
    with pytest.raises(NoRouteError, match=r"linguonnx\[rules\]"):
        load_translator(model=MODEL).translate(LINES[0], model=MODEL)


# desacordo_ortografico docs/grammar.md: convert_grammar("Ele havia sido avisado.",
# "pt-BR", "pt-PT") == 'Ele tinha sido avisado.'; the same rule gives tinha for havia.
def test_the_converter_changes_the_grammar_after_the_words():
    translator = load_translator()
    assert translator.translate("Ele havia sido avisado.", "pt", "pt-PT") \
        == "Ele tinha sido avisado."
    assert translator.translate("Ele havia comido.", "pt", "pt-PT") == "Ele tinha comido."


def test_the_converter_puts_the_clitic_after_the_verb_and_makes_the_adjective_agree():
    # European clitic placement and agreement, desacordo_ortografico docs (#233, #234).
    translator = load_translator()
    assert translator.translate("Você deve se registrar antes de sexta-feira.", "pt", "pt-PT") \
        == "Você deve registar-se antes de sexta-feira."
    assert translator.translate("Me desculpe.", "pt", "pt-PT") == "Desculpe-me."
    assert translator.translate("Não se preocupe.", "pt", "pt-PT") == "Não se preocupe."
    assert translator.translate("A minha tela nova.", "pt", "pt-PT") == "O meu ecrã novo."


def test_the_converter_still_changes_the_words():
    assert load_translator().translate("O usuário abriu a tela.", "pt", "pt-PT") \
        == "O utilizador abriu o ecrã."


def test_the_converter_changes_the_spelling():
    """Live output of desacordo_ortografico.convert(..., "ao1990-br", "ao1990-pt")."""
    assert load_translator().translate(
        "Entraremos em contato com o gerente amanhã.", "pt", "pt-PT") \
        == "Entraremos em contacto com o gerente amanhã."


def test_the_steps_run_in_the_order_words_spelling_grammar():
    line = "Ele havia comido perto da tela do contato."
    expected = convert_grammar(
        convert(convert_vocabulary(line, "pt-BR", "pt-PT"), "ao1990-br", "ao1990-pt"),
        "pt-BR", "pt-PT")
    assert load_translator().translate(line, "pt", "pt-PT") == expected
    assert expected.startswith("Ele tinha comido perto do ecrã do contacto")


def test_the_registry_lists_the_steps_words_spelling_grammar():
    entry = list_models(kind="translate")["desacordo-pt-PT"]
    steps = [entry] + entry["then"]
    assert [(s["callable"], s["callable_args"]) for s in steps] == [
        ("desacordo_ortografico:convert_vocabulary", {"source": "pt-BR", "target": "pt-PT"}),
        ("desacordo_ortografico:convert", {"source": "ao1990-br", "target": "ao1990-pt"}),
        ("desacordo_ortografico:convert_grammar", {"source": "pt-BR", "target": "pt-PT"}),
    ]
