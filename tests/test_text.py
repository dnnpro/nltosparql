"""SPARQL text helpers and the registry's argument checks."""

import asyncio

import pytest

from fakes import MemoryBackend
from nltosparql.api import build_registry
from nltosparql.sparql.text import expand_iri, literal, query_form

PREFIXES = {"ex": "http://example.org/"}


def test_literal_escapes_quotes_and_backslashes():
    assert literal('a "b" \\ c\nd') == '"a \\"b\\" \\\\ c\\nd"'


@pytest.mark.parametrize("value,expected", [
    ("<http://example.org/a>", "http://example.org/a"),
    ("http://example.org/a", "http://example.org/a"),
    ("ex:a", "http://example.org/a"),
    ("urn:x:1", "urn:x:1"),
])
def test_expand_iri(value, expected):
    assert expand_iri(value, PREFIXES) == expected


@pytest.mark.parametrize("value", ["http://x.org/a> } DROP ALL", "no iri", "", "a b:c"])
def test_expand_iri_rejects(value):
    with pytest.raises(ValueError):
        expand_iri(value, PREFIXES)


@pytest.mark.parametrize("query,form", [
    ("SELECT * {}", "SELECT"),
    ("PREFIX ex: <http://e/>\n# note\nask { ?s ?p ?o }", "ASK"),
    ("BASE <http://e/> PREFIX : <http://e/> INSERT DATA {}", "INSERT"),
    ("", None),
])
def test_query_form(query, form):
    assert query_form(query) == form


def test_registry_checks_arguments_of_builtin_functions():
    backend = MemoryBackend()
    reg = build_registry(backend=backend, prefixes=PREFIXES)
    bad = asyncio.run(reg.execute_function("get_entity_properties",
                                           {"entity": "x> } DROP ALL"}))
    assert not bad.success and "not a valid IRI" in bad.error
    assert backend.queries == []

    asyncio.run(reg.execute_function("search_entity", {"query": 'Say "hi"', "limit": "999"}))
    sent = backend.queries[-1]
    assert 'LCASE("Say \\"hi\\"")' in sent and "LIMIT 100" in sent

    asyncio.run(reg.execute_function("explore_property_values", {"property": "ex:p"}))
    assert "<http://example.org/p>" in backend.queries[-1]
