"""Schema digest from ontology files, and with introspection from a fake graph."""

import asyncio
from pathlib import Path

from fakes import MemoryBackend
from nltosparql import schema as S

ONTO = str(Path(__file__).resolve().parents[1] / "ontologies" / "example_ontology.ttl")
EX = "http://example.org/onto#"


def test_digest_from_file_lists_classes_and_properties():
    digest = asyncio.run(S.build_schema(ontology_files=[ONTO], introspect=False))
    text = digest.text
    assert "Persona" in text and "Ricercatore" in text
    assert "partecipaA" in text and "→" in text
    assert EX in digest.prefixes.values()
    assert "brick" not in digest.prefixes  # only declared or derived prefixes


def test_digest_with_introspection():
    rows = {
        S.Q_CLASS_COUNTS: [{"c": EX + "Persona", "n": "3"}, {"c": EX + "Progetto", "n": "2"}],
        S.Q_CLASS_PROPS: [{"c": EX + "Persona", "p": EX + "nome", "n": "3"},
                          {"c": EX + "Persona", "p": EX + "stato", "n": "3"},
                          {"c": EX + "Persona", "p": EX + "partecipaA", "n": "2"}],
        S.Q_TARGETS: [{"c": EX + "Persona", "p": EX + "partecipaA", "t": EX + "Progetto",
                       "n": "2"}],
        S.Q_LITERALS: [{"p": EX + "nome", "d": "3", "n": "3", "ex": "Anna", "len": "5", "dt": ""},
                       {"p": EX + "stato", "d": "2", "n": "6", "ex": "attivo", "len": "8",
                        "dt": ""}],
        "VALUES ?p": [{"p": EX + "stato", "o": "attivo", "n": "4"},
                      {"p": EX + "stato", "o": "chiuso", "n": "2"}],
    }
    backend = MemoryBackend(rows={**{k: v for k, v in rows.items()}, S.Q_TBOX: [],
                                  S.Q_RESTRICTIONS: []})
    digest = asyncio.run(S.build_schema(backend=backend, ontology_files=[ONTO]))
    text = digest.text
    pfx = next(p for p, ns in digest.prefixes.items() if ns == EX)
    assert f"{pfx}:Persona" in text and "(3)" in text
    assert f"{pfx}:partecipaA" in text and f"→ {pfx}:Progetto" in text
    assert 'one of: "attivo" (4), "chiuso" (2)' in text
    assert 'e.g. "Anna"' in text


def test_digest_shows_the_forms_of_mixed_format_literals():
    rows = {
        S.Q_CLASS_COUNTS: [{"c": EX + "Opera", "n": "4"}],
        S.Q_CLASS_PROPS: [{"c": EX + "Opera", "p": EX + "data", "n": "4"},
                          {"c": EX + "Opera", "p": EX + "nome", "n": "4"}],
        S.Q_TARGETS: [],
        S.Q_LITERALS: [{"p": EX + "data", "d": "4", "n": "4", "ex": "1999", "len": "10", "dt": ""},
                       {"p": EX + "nome", "d": "4", "n": "4", "ex": "Anna", "len": "9", "dt": ""}],
        "LIMIT 20000": [{"p": EX + "data", "o": "1999", "n": "1"},
                        {"p": EX + "data", "o": "2004", "n": "1"},
                        {"p": EX + "data", "o": "2001-2003", "n": "1"},
                        {"p": EX + "data", "o": "2017-06-23", "n": "1"},
                        {"p": EX + "nome", "o": "Anna", "n": "2"},
                        {"p": EX + "nome", "o": "Gian Luca", "n": "2"}],
        S.Q_TBOX: [], S.Q_RESTRICTIONS: [],
    }
    text = asyncio.run(S.build_schema(backend=MemoryBackend(rows=rows))).text
    assert 'several forms, e.g. "1999" (2), "2001-2003" (1), "2017-06-23" (1)' in text
    assert 'e.g. "Anna"' in text and "Gian Luca" not in text  # names: no digits, no forms


def test_value_shape():
    assert S.value_shape("2003-05") == "9999-99"
    assert S.value_shape("circa 1970") == "a 9999"


def test_guess_prefix():
    assert S._guess_prefix("https://www.example.org/ontology#") == "example"
    assert S._guess_prefix("https://ontology.acme.com/core#") == "acme"
    assert S._guess_prefix("http://purl.org/ontology/bibo/") == "bibo"
