"""The agent loop's rules, with a scripted LLM and an in-memory backend."""

import asyncio

from fakes import MemoryBackend, ScriptedLLM, call
from nltosparql.api import generate_query

GOOD = "SELECT ?x WHERE { ?x a <urn:C> }"
EMPTY = "SELECT ?x WHERE { ?x a <urn:EMPTY> }"
BROKEN = "SELECT ?x WHERE { BROKEN }"


def run(turns, backend=None, **kw):
    llm = ScriptedLLM(turns)
    out = asyncio.run(generate_query("q?", llm=llm, backend=backend or MemoryBackend(),
                                     kg="test", **kw))
    return out, llm


def test_parallel_calls_keep_their_ids():
    out, llm = run([
        [call("search_entity", query="x"), call("execute_query", sparql=GOOD)],
        [call("answer", sparql=GOOD)],
    ])
    assert out["status"] == "success"
    history = llm.requests[1]["messages"]
    assistant = history[2]
    ids = [c.tool_call_id for c in assistant.tool_calls]
    assert len(ids) == 2 and len(set(ids)) == 2
    assert [m.tool_call_id for m in history[3:5]] == ids
    assert all(m.role == "tool" for m in history[3:5])


def test_untested_answer_is_run_and_a_failing_one_is_sent_back():
    out, llm = run([
        [call("answer", sparql=BROKEN)],
        [call("answer", sparql=GOOD)],
    ])
    assert out["status"] == "success" and out["result"]["sparql_query"] == GOOD
    first = out["function_calls"][0]
    assert first["function"] == "answer" and not first["success"]
    assert "fails" in first["error"]


def test_empty_result_needs_confirmation():
    out, _ = run([[call("answer", sparql=EMPTY)], [call("answer", sparql=EMPTY)]])
    assert out["status"] == "success" and out["result"]["row_count"] == 0
    assert "no rows" in out["function_calls"][0]["error"]


def test_last_turn_only_offers_the_finish_tools():
    out, llm = run([[call("search_entity", query="x")], [call("answer", sparql=GOOD)]],
                   max_iterations=2)
    assert out["status"] == "success"
    assert "search_entity" in llm.tool_names(0)
    assert sorted(llm.tool_names(1)) == ["answer", "cancel"]
    assert llm.requests[1]["tool_choice"] == "required"


def test_last_turn_offers_only_answer_once_a_query_returned_rows():
    out, llm = run([[call("execute_query", sparql=GOOD)], [call("answer", sparql=GOOD)]],
                   max_iterations=2)
    assert out["status"] == "success"
    assert llm.tool_names(1) == ["answer"]
    assert llm.requests[1]["tool_choice"] == {"type": "function", "function": {"name": "answer"}}
    assert "call answer now" in llm.requests[1]["messages"][-1].content


def test_text_replies_are_nudged_then_forced():
    out, llm = run(["thinking...", "still thinking", [call("answer", sparql=GOOD)]])
    assert out["status"] == "success"
    assert llm.requests[1]["messages"][-1].role == "user"
    assert sorted(llm.tool_names(2)) == ["answer", "cancel"]


def test_timeout_reports_the_best_query_that_ran():
    out, _ = run([
        [call("execute_query", sparql=GOOD)],
        [call("execute_query", sparql=EMPTY)],
        [call("answer", sparql=BROKEN)],
    ], max_iterations=3)
    assert out["status"] == "timeout"
    assert out["best_sparql"] == GOOD


def test_usage_is_summed():
    out, _ = run([[call("execute_query", sparql=GOOD)], [call("answer", sparql=GOOD)]])
    assert out["usage"]["llm_calls"] == 2
    assert out["usage"]["prompt_tokens"] == 20
    assert abs(out["usage"]["cost"] - 0.002) < 1e-9


def test_updates_are_refused():
    backend = MemoryBackend()
    out, _ = run([[call("execute_query", sparql="INSERT DATA { <urn:a> <urn:b> <urn:c> }")],
                  [call("cancel", explanation="x")]], backend=backend)
    first = out["function_calls"][0]
    assert not first["success"] and "Only SELECT" in first["error"]
    assert backend.queries == []


def test_result_rows_are_capped():
    rows = [{"x": f"urn:{i}"} for i in range(50)]
    out, llm = run([[call("execute_query", sparql="SELECT * WHERE { MANY }")],
                    [call("cancel", explanation="x")]],
                   backend=MemoryBackend(rows={"MANY": rows}))
    result = out["function_calls"][0]["result"]
    assert result["count"] == 50 and len(result["rows"]) == 20 and "note" in result
