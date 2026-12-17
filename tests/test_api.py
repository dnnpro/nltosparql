"""Library API: functions reach an injected backend, and the host's prompt section and
functions are used."""

import asyncio

from fakes import MemoryBackend, ScriptedLLM, call
from nltosparql.api import build_registry, generate_query
from nltosparql.functions.base import BaseFunction, FunctionDefinition, FunctionResult
from nltosparql.sparql.backend import current_backend

QUERY = "SELECT ?x WHERE { ?x a <urn:C> }"


def test_functions_use_the_injected_backend():
    backend = MemoryBackend()
    llm = ScriptedLLM([[call("execute_query", sparql=QUERY)], [call("answer", sparql=QUERY)]])
    out = asyncio.run(generate_query("which?", llm=llm, backend=backend, kg="nowhere",
                                     instructions="HOST DIALECT NOTE"))
    assert out["status"] == "success"
    assert out["result"]["sparql_query"] == QUERY and out["result"]["row_count"] == 1
    assert QUERY in backend.queries[0]
    assert "HOST DIALECT NOTE" in llm.requests[0]["messages"][0].content
    assert current_backend() is None  # reset after each call


def test_unknown_kg_without_backend_fails_cleanly():
    llm = ScriptedLLM([[call("execute_query", sparql=QUERY)],
                       [call("cancel", explanation="no endpoint")]])
    out = asyncio.run(generate_query("which?", llm=llm, kg="no-such-kg", max_iterations=3))
    first = out["function_calls"][0]
    assert first["success"] is False and "Unknown knowledge graph" in first["error"]
    assert out["status"] == "cancelled"


class Echo(BaseFunction):
    def __init__(self):
        super().__init__("echo", "Echo the text")

    def get_definition(self):
        return FunctionDefinition(name=self.name, description=self.description)

    async def execute(self, **kwargs):
        return FunctionResult(success=True, result=kwargs.get("query"))


def test_build_registry_adds_and_excludes():
    reg = build_registry(extra_functions=[Echo()], exclude=["find_relationship_paths"])
    names = reg.list_functions()
    assert "echo" in names and "find_relationship_paths" not in names
    assert "execute_query" in names and "cancel" in names
    # a fresh registry each time: the global cache is untouched
    assert "echo" not in build_registry().list_functions()


def test_host_functions_get_their_arguments_unchanged():
    reg = build_registry(extra_functions=[Echo()])
    out = asyncio.run(reg.execute_function("echo", {"query": 'say "hi"'}))
    assert out.result == 'say "hi"'
