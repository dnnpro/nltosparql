"""Test doubles: a scripted LLM and an in-memory SPARQL backend (no network)."""

from nltosparql.llm.base import BaseLLM, FunctionCall, LLMResponse
from nltosparql.sparql.qlever_client import SPARQLResult


def call(name, **args):
    return FunctionCall(name=name, arguments=args)


class ScriptedLLM(BaseLLM):
    """Returns the scripted turns in order. A turn is a list of calls, or a string
    (a text reply without calls). Records what each request offered."""

    def __init__(self, turns, usage=None):
        super().__init__("scripted")
        self.turns = list(turns)
        self.requests = []
        self.usage = usage or {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001}

    async def generate(self, messages, functions=None, function_call=None):
        return await self.generate_with_tools(messages, functions, function_call)

    async def generate_with_tools(self, messages, tools=None, tool_choice=None):
        self.requests.append({"messages": list(messages), "tools": tools,
                              "tool_choice": tool_choice})
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return LLMResponse(content=turn, finish_reason="stop", usage=self.usage)
        return LLMResponse(function_calls=list(turn), finish_reason="tool_calls",
                           usage=self.usage)

    def tool_names(self, i):
        return [t["function"]["name"] for t in self.requests[i]["tools"]]


class MemoryBackend:
    """Answers by keyword: BROKEN fails, EMPTY returns no rows, else one row. `rows`
    overrides the answer for queries containing a given key."""

    def __init__(self, rows=None):
        self.queries = []
        self.rows = rows or {}

    async def execute_query(self, query, limit=None, timeout=None):
        self.queries.append(query)
        for key, rows in self.rows.items():
            if key in query:
                cols = list(rows[0].keys()) if rows else []
                return SPARQLResult(success=True, results=rows, columns=cols)
        if "BROKEN" in query:
            return SPARQLResult(success=False, error="HTTP 400: parse error")
        if "EMPTY" in query:
            return SPARQLResult(success=True, results=[], columns=["x"])
        return SPARQLResult(success=True, results=[{"x": "urn:a"}], columns=["x"])


class RdflibBackend:
    """Runs the queries on an in-memory rdflib graph (Turtle text): a real SPARQL engine,
    so tests exercise the actual queries. `fail` makes queries containing it fail."""

    def __init__(self, turtle, fail=None):
        import rdflib
        self.graph = rdflib.Graph()
        self.graph.parse(data=turtle, format="turtle")
        self.fail = fail
        self.queries = []

    async def execute_query(self, query, limit=None, timeout=None):
        self.queries.append(query)
        if self.fail and self.fail in query:
            return SPARQLResult(success=False, error="HTTP 503: timeout")
        try:
            result = self.graph.query(query)
        except Exception as e:  # parse or evaluation errors
            return SPARQLResult(success=False, error=str(e))
        cols = [str(v) for v in result.vars]
        rows = [{c: str(row[c]) for c in cols if row[c] is not None} for row in result]
        return SPARQLResult(success=True, results=rows, columns=cols)
