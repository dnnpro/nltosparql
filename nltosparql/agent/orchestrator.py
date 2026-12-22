"""Agent orchestrator for NL-to-SPARQL conversion using native tool calling.

The loop: the model sees the question, the schema context and the functions; each turn it
calls functions (several at once if it likes) and reads their results. It ends by calling
`answer` with its query, or `cancel`. Rules the loop enforces instead of hoping for them:

- `answer` is only accepted for a query that runs: one tested with execute_query, or
  tested by the loop itself. A query with no rows is sent back once for confirmation.
- On the last turn (and after repeated turns without a function call) the model may only
  call `answer` or `cancel`, and must call one.
- Function results are truncated before they enter the conversation.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from ..functions.base import FunctionResult
from ..functions.registry import FunctionRegistry
from ..llm.base import BaseLLM, FunctionCall, LLMMessage, LLMResponse
from ..settings import load_config

FINISH_FUNCTIONS = ("answer", "cancel")

RULES = """How to work:
1. Explore only what the schema does not already tell you: the IRI of a named thing, the
   exact literal values a property uses (for FILTERs), how an entity is described. Keep
   result limits low (5-10). Independent lookups go in the same turn, as parallel calls.
2. If a function fails or finds nothing, change the arguments or use another function;
   do not repeat the same call.
3. Answer as soon as your query has the structure the question asks for (the right
   classes, constraints and output) and returns plausible results. You may call answer
   directly with an untested query: it is run for you, and you hear back if it fails or
   returns nothing. Rewording a query that already works rarely improves it and costs a
   turn; test further only when something is uncertain.
4. Include every PREFIX the query uses. You have {turns} turns; on the last one you can
   only call answer or cancel."""

CONTINUE = ("Continue by calling a function. When your query is ready, call answer with it.")
FINAL_TURN = ("No more exploration: call answer now with your best tested query, the one "
              "whose results best answer the question.")
FINAL_TURN_OR_CANCEL = FINAL_TURN[:-1] + ", or cancel if no query worked."


def _normalize(sparql: str) -> str:
    return " ".join(str(sparql).split())


class AgentOrchestrator:
    """Orchestrates the NL-to-SPARQL conversion process using LLM with function calling."""

    def __init__(
        self,
        llm: BaseLLM,
        function_registry: FunctionRegistry,
        max_iterations: int = 20,
        enable_feedback: bool = True,
        max_feedback_loops: int = 2,
        verbose: bool = False,
        ontology_content: Optional[str] = None,
        event_callback: Optional[Any] = None,
        instructions: Optional[str] = None,
    ):
        self.llm = llm
        self.function_registry = function_registry
        self.max_iterations = max(1, int(max_iterations))
        # Kept for compatibility; the loop's own rules replace the old feedback prompts.
        self.enable_feedback = enable_feedback
        self.max_feedback_loops = max_feedback_loops
        self.verbose = verbose
        self.ontology_content = ontology_content
        self.event_callback = event_callback
        # Extra prompt section from the host application (query dialect, conventions).
        self.instructions = instructions

        functions_cfg = load_config().get("functions") or {}
        self.max_result_chars = int(functions_cfg.get("max_result_chars", 8000))
        self.max_text_turns = 2

        self._reset()

    def _reset(self) -> None:
        self.conversation_history: List[LLMMessage] = []
        self.function_results: List[Dict[str, Any]] = []
        self.iteration_count = 0
        self.usage: Dict[str, Any] = {"llm_calls": 0, "prompt_tokens": 0,
                                      "completion_tokens": 0, "cost": 0.0,
                                      "turn_log": []}  # per turn: tokens, seconds, result size
        self._tested: Dict[str, int] = {}  # normalized query -> row count
        self._empty_confirmations: set = set()
        self._text_turns = 0

    # -- helpers -----------------------------------------------------------------------

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    async def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        if self.event_callback is not None:
            await self.event_callback(event_type, data)

    def _create_system_prompt(self, question: str, kg_name: str) -> str:
        parts = [
            "You write one SPARQL query that answers the user's question over a knowledge "
            "graph. Use the functions to learn what you need about the graph."
        ]
        if self.ontology_content:
            parts.append(
                "Schema of the knowledge graph:\n\n" + self.ontology_content.strip() + "\n\n"
                "Respect it: classes, property domains and ranges, and the value formats it "
                "shows. If it already tells you how to write the query, write it right "
                "away."
            )
        if self.instructions:
            parts.append(self.instructions.strip())
        parts.append(RULES.format(turns=self.max_iterations))
        return "\n\n".join(parts)

    def _tools(self, only: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        defs = self.function_registry.get_function_definitions()
        if only is not None:
            defs = [d for d in defs if d["name"] in only]
        return [{"type": "function", "function": d} for d in defs]

    def _finish_names(self) -> List[str]:
        available = set(self.function_registry.list_functions())
        return [name for name in FINISH_FUNCTIONS if name in available]

    def _format_result(self, name: str, result: FunctionResult) -> str:
        if not result.success:
            return f"Error: {result.error}"
        text = json.dumps(result.result, ensure_ascii=False, default=str)
        if len(text) > self.max_result_chars:
            text = text[: self.max_result_chars] + " ... [truncated]"
        return text

    def _add_usage(self, response: LLMResponse) -> None:
        self.usage["llm_calls"] += 1
        for key in ("prompt_tokens", "completion_tokens"):
            self.usage[key] += int(response.usage.get(key) or 0)
        self.usage["cost"] += float(response.usage.get("cost") or 0.0)

    async def _call_llm(self, forced: bool) -> Optional[LLMResponse]:
        finish = self._finish_names()
        tool_choice: Union[str, Dict[str, Any]] = "auto"
        tools = self._tools()
        if forced and finish:
            # Once a tested query has returned rows, giving up is not an option.
            if "answer" in finish and any(n > 0 for n in self._tested.values()):
                finish = ["answer"]
            note = FINAL_TURN if finish == ["answer"] else FINAL_TURN_OR_CANCEL
            self.conversation_history.append(LLMMessage(role="user", content=note))
            tools = self._tools(finish)
            tool_choice = ("required" if len(finish) > 1
                           else {"type": "function", "function": {"name": finish[0]}})
        started = time.perf_counter()
        try:
            response = await self.llm.generate_with_tools(
                messages=self.conversation_history, tools=tools, tool_choice=tool_choice
            )
        except Exception as e:  # provider errors end the run with status 'error'
            self._log(f"Error getting LLM response: {e}")
            self._llm_error = str(e)
            return None
        self._add_usage(response)
        self.usage["turn_log"].append({
            "turn": self.iteration_count,
            "prompt_tokens": int(response.usage.get("prompt_tokens") or 0),
            "completion_tokens": int(response.usage.get("completion_tokens") or 0),
            "llm_s": round(time.perf_counter() - started, 2),
            "calls": len(response.function_calls or []),
            "tool_s": 0.0, "result_chars": 0})
        return response

    async def _check_answer(self, sparql: str, last: bool) -> Optional[str]:
        """None if the submitted query may be accepted, else what to tell the model. On the
        last turn a query that runs is accepted even with no rows."""
        if "execute_query" not in self.function_registry.list_functions():
            return None
        key = _normalize(sparql)
        if key not in self._tested:
            result = await self.function_registry.execute_function(
                "execute_query", {"sparql": sparql}
            )
            if not result.success:
                return (f"The submitted query fails: {result.error}. Fix it, test it with "
                        "execute_query, then call answer again.")
            self._tested[key] = int((result.result or {}).get("count", 0))
        if self._tested[key] == 0 and key not in self._empty_confirmations and not last:
            self._empty_confirmations.add(key)
            return ("The submitted query returns no rows. If that is really the answer, call "
                    "answer again with the same query; otherwise fix the query first.")
        return None

    def _record(self, name: str, arguments: Dict[str, Any], result: FunctionResult) -> None:
        self.function_results.append({
            "iteration": self.iteration_count,
            "function": name,
            "arguments": arguments,
            "result": result.result if result.success else None,
            "error": result.error if not result.success else None,
            "success": result.success,
        })
        if name == "execute_query" and result.success:
            count = int((result.result or {}).get("count", 0))
            self._tested[_normalize(arguments.get("sparql", ""))] = count

    # -- main loop ---------------------------------------------------------------------

    async def process_question(self, question: str, kg_name: str = "wikidata") -> Dict[str, Any]:
        """Process a natural language question and generate SPARQL query."""
        self._reset()
        self._llm_error = ""
        self._log(f"Question: {question} (knowledge graph: {kg_name})")
        self.conversation_history = [
            LLMMessage(role="system", content=self._create_system_prompt(question, kg_name)),
            LLMMessage(role="user", content=question),
        ]

        while self.iteration_count < self.max_iterations:
            self.iteration_count += 1
            last = self.iteration_count == self.max_iterations
            forced = last or self._text_turns >= self.max_text_turns
            self._log(f"Turn {self.iteration_count}/{self.max_iterations}"
                      + (" (must answer)" if forced else ""))

            response = await self._call_llm(forced)
            if response is None:
                await self._emit("error", {"message": "LLM failed to respond"})
                return self._create_error_result(
                    f"LLM failed to respond: {self._llm_error}" if self._llm_error
                    else "LLM failed to respond")

            if not response.function_calls:
                self._text_turns += 1
                content = response.content or ""
                self._log(f"Model text without a function call: {content[:400]}")
                await self._emit("reasoning", {"iteration": self.iteration_count,
                                               "content": content})
                self.conversation_history.append(LLMMessage(role="assistant", content=content))
                self.conversation_history.append(LLMMessage(role="user", content=CONTINUE))
                continue

            calls: List[FunctionCall] = []
            for i, call in enumerate(response.function_calls):
                if not call.tool_call_id:
                    call = call.model_copy(update={
                        "tool_call_id": f"call_{self.iteration_count}_{i}"})
                calls.append(call)
            self.conversation_history.append(LLMMessage(
                role="assistant", content=response.content or "", tool_calls=calls))

            started = time.perf_counter()
            outcome = await self._run_calls(calls, last)
            self.usage["turn_log"][-1]["tool_s"] = round(time.perf_counter() - started, 2)
            if outcome is not None:
                return outcome

        return self._create_timeout_result()

    async def _run_calls(self, calls: List[FunctionCall], last: bool) -> Optional[Dict[str, Any]]:
        """Run one turn's calls; return the final result if the run ends."""
        final: Optional[Dict[str, Any]] = None
        for call in calls:
            name, arguments = call.name, dict(call.arguments or {})
            if final is not None:  # the run ended earlier in this turn: answer the call anyway
                self._reply(call, "Skipped: the run has ended.")
                continue
            self._log(f"Call {name}({json.dumps(arguments, ensure_ascii=False)[:300]})")
            await self._emit("function_call", {"iteration": self.iteration_count,
                                               "function": name, "arguments": arguments})

            problem = (await self._check_answer(arguments.get("sparql", ""), last)
                       if name == "answer" else None)
            if problem and last:  # no turn left to fix it
                result = FunctionResult(success=False, error=problem)
                self._record(name, arguments, result)
                self._reply(call, f"Error: {problem}")
                final = self._create_timeout_result(submitted=arguments.get("sparql"))
                continue
            if problem:
                result = FunctionResult(success=False, error=problem)
            else:
                result = await self.function_registry.execute_function(name, arguments)

            self._record(name, arguments, result)
            self._log(f"  -> {'ok' if result.success else 'error'}: "
                      f"{self._format_result(name, result)[:300]}")
            await self._emit("function_result", {
                "iteration": self.iteration_count, "function": name,
                "success": result.success,
                "result": result.result if result.success else None,
                "error": result.error if not result.success else None,
            })
            self._reply(call, self._format_result(name, result))

            if name == "answer" and result.success:
                await self._emit("complete", {"status": "success"})
                final = self._process_answer_result(result, arguments.get("sparql", ""))
            elif name == "cancel" and result.success:
                await self._emit("complete", {"status": "cancelled"})
                final = self._process_cancel_result(result)
        return final

    def _reply(self, call: FunctionCall, content: str) -> None:
        if self.usage["turn_log"]:
            self.usage["turn_log"][-1]["result_chars"] += len(content)
        self.conversation_history.append(LLMMessage(
            role="tool", name=call.name, tool_call_id=call.tool_call_id, content=content))

    # -- results -----------------------------------------------------------------------

    def _base(self) -> Dict[str, Any]:
        return {
            "iterations": self.iteration_count,
            "function_calls": self.function_results,
            "usage": {**self.usage, "turn_log": list(self.usage["turn_log"])},
            "conversation_history": [m.model_dump() for m in self.conversation_history],
        }

    def _process_answer_result(self, result: FunctionResult, sparql: str) -> Dict[str, Any]:
        data = dict(result.result or {})
        data["row_count"] = self._tested.get(_normalize(sparql))
        return {"status": "success", "result": data, **self._base()}

    def _process_cancel_result(self, result: FunctionResult) -> Dict[str, Any]:
        return {"status": "cancelled", "result": result.result, **self._base()}

    def _create_error_result(self, error: str) -> Dict[str, Any]:
        return {"status": "error", "error": error, **self._base()}

    def _create_timeout_result(self, submitted: Optional[str] = None) -> Dict[str, Any]:
        """No accepted answer: report the best query seen (one that returned rows, else
        the last one that ran, else the submitted one)."""
        out = {"status": "timeout",
               "error": f"No accepted answer within {self.max_iterations} turns",
               **self._base()}
        runs = [f for f in self.function_results
                if f["function"] == "execute_query" and f["success"]]
        best = next((f for f in reversed(runs) if (f["result"] or {}).get("count")), None)
        best = best or (runs[-1] if runs else None)
        if best is not None:
            sparql = best["arguments"].get("sparql", "")
            out["best_sparql"] = sparql
            out["best_attempt"] = {"sparql": sparql,
                                   "count": (best["result"] or {}).get("count", 0)}
        elif submitted:
            out["best_sparql"] = submitted
            out["best_attempt"] = {"sparql": submitted, "count": None}
        return out

    def get_execution_summary(self) -> Dict[str, Any]:
        """Get summary of execution."""
        ok = [f for f in self.function_results if f["success"]]
        names = {f["function"] for f in self.function_results}
        return {
            "total_iterations": self.iteration_count,
            "total_function_calls": len(self.function_results),
            "successful_function_calls": len(ok),
            "failed_function_calls": len(self.function_results) - len(ok),
            "function_call_breakdown": {
                n: sum(1 for f in self.function_results if f["function"] == n) for n in names
            },
            "usage": dict(self.usage),
        }
