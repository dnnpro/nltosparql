"""Where the tools send their SPARQL.

By default a tool resolves the knowledge graph name to an endpoint URL from the
configuration and opens a QLeverClient (it speaks the standard SPARQL protocol, so any
endpoint works). A host application can instead inject its own backend, any object with
the `execute_query` method below, for the duration of a call with `using_backend`. The
function registry does this when it was given a backend.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Iterator, Optional

from ..settings import load_config
from .qlever_client import QLeverClient, SPARQLResult

try:  # Python 3.8+: typing.Protocol
    from typing import Protocol
except ImportError:  # pragma: no cover
    Protocol = object  # type: ignore[assignment,misc]


class SparqlBackend(Protocol):
    """Anything that runs a SPARQL query and returns a SPARQLResult."""

    async def execute_query(
        self, query: str, limit: Optional[int] = None, timeout: Optional[int] = None
    ) -> SPARQLResult: ...


# Stand-in endpoint URL reported while a backend is injected.
INJECTED = "injected:backend"

_current: ContextVar[Optional[SparqlBackend]] = ContextVar("nltosparql_backend", default=None)


def current_backend() -> Optional[SparqlBackend]:
    return _current.get()


@contextmanager
def using_backend(backend: Optional[SparqlBackend]) -> Iterator[None]:
    """Route the tools' queries to `backend` inside the block (None: no change)."""
    if backend is None:
        yield
        return
    token = _current.set(backend)
    try:
        yield
    finally:
        _current.reset(token)


def endpoint_for(kg: str) -> Optional[str]:
    """Endpoint URL for a knowledge graph name, or None if it is unknown."""
    if _current.get() is not None:
        return INJECTED
    return (load_config().get("endpoints") or {}).get(kg)


@asynccontextmanager
async def open_client(endpoint_url: str) -> AsyncIterator[SparqlBackend]:
    """The injected backend if there is one, else a client for `endpoint_url`."""
    backend = _current.get()
    if backend is not None:
        yield backend
        return
    async with QLeverClient(endpoint_url) as client:
        yield client
