"""Library entry point for host applications.

    from nltosparql.api import generate_query
    result = await generate_query(question, llm=client, backend=my_backend,
                                  instructions="...", ontology_text=schema)

`backend` (see sparql/backend.py) runs every SPARQL query the agent's functions send;
without it, `kg` must name an endpoint in the configuration. `instructions` is an extra
prompt section, e.g. the query dialect the host expects. `extra_functions` are added to
(and may replace) the standard functions; `exclude` removes standard ones by name.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Iterable, Optional

from .agent.orchestrator import AgentOrchestrator
from .functions.base import BaseFunction
from .functions.factory import default_functions
from .functions.registry import FunctionRegistry
from .llm.base import BaseLLM
from .sparql.backend import SparqlBackend


def build_registry(
    kg: str = "generic",
    backend: Optional[SparqlBackend] = None,
    extra_functions: Iterable[BaseFunction] = (),
    exclude: Iterable[str] = (),
) -> FunctionRegistry:
    """A registry with the standard functions, minus `exclude`, plus `extra_functions`."""
    registry = FunctionRegistry(kg_name=kg, backend=backend)
    skip = set(exclude)
    for name, function in default_functions(kg).items():
        if name not in skip:
            registry.register(function)
    for function in extra_functions:
        registry.register(function)
    return registry


async def generate_query(
    question: str,
    *,
    llm: BaseLLM,
    backend: Optional[SparqlBackend] = None,
    kg: str = "generic",
    ontology_text: Optional[str] = None,
    instructions: Optional[str] = None,
    extra_functions: Iterable[BaseFunction] = (),
    exclude: Iterable[str] = (),
    max_iterations: int = 20,
    verbose: bool = False,
    event_callback: Optional[Callable[[str, Dict[str, Any]], Awaitable[None]]] = None,
) -> Dict[str, Any]:
    """Run the agent on one question. Returns the orchestrator's result dict: `status`
    ('success', 'cancelled', 'timeout' or 'error'), `result` (for success: `sparql_query`,
    `answer`, `explanation`), `iterations` and `function_calls`."""
    agent = AgentOrchestrator(
        llm=llm,
        function_registry=build_registry(kg, backend, extra_functions, exclude),
        max_iterations=max_iterations,
        verbose=verbose,
        ontology_content=ontology_text,
        instructions=instructions,
        event_callback=event_callback,
    )
    return await agent.process_question(question, kg)
