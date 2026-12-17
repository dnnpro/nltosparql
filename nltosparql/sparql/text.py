"""Safe pieces of SPARQL text: string literals, IRIs from model arguments, query form."""

from __future__ import annotations

import re
from typing import Dict, Optional

_IRI_BAD = re.compile(r'[\s<>"{}|^`\\]')
_PNAME = re.compile(r"^([A-Za-z][\w.-]*)?:([^\s/]*)$")
_PROLOGUE = re.compile(r"\A(?:\s+|#[^\n]*\n|(?:PREFIX\s+[\w.-]*:\s*<[^>]*>)|(?:BASE\s*<[^>]*>))*", re.I)

READ_FORMS = ("SELECT", "ASK", "CONSTRUCT", "DESCRIBE")


def literal(text: str) -> str:
    """A SPARQL string literal (with quotes) for arbitrary text."""
    escaped = (
        str(text)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def literal_body(text: str) -> str:
    """The escaped text without the surrounding quotes (for templates that add them)."""
    return literal(text)[1:-1]


def expand_iri(value: str, prefixes: Optional[Dict[str, str]] = None) -> str:
    """The bare IRI for `value`: `<iri>`, `iri` or a prefixed name known in `prefixes`.
    Raises ValueError for anything that cannot be put inside `<...>` safely."""
    v = str(value).strip()
    if v.startswith("<") and v.endswith(">"):
        v = v[1:-1].strip()
    m = _PNAME.match(v)
    if m and prefixes and (m.group(1) or "") in prefixes and "://" not in v:
        v = prefixes[m.group(1) or ""] + m.group(2)
    if not v or _IRI_BAD.search(v) or ":" not in v:
        raise ValueError(f"not a valid IRI: {value!r} (give a full IRI or a known prefixed name)")
    return v


def looks_like_iri(value: str, prefixes: Optional[Dict[str, str]] = None) -> bool:
    try:
        expand_iri(value, prefixes)
    except ValueError:
        return False
    v = str(value).strip().strip("<>")
    return "://" in v or v.startswith("urn:") or bool(_PNAME.match(v) and prefixes and
                                                       v.partition(":")[0] in prefixes)


def query_form(query: str) -> Optional[str]:
    """SELECT/ASK/CONSTRUCT/DESCRIBE for a query, the first keyword of anything else
    (e.g. INSERT for an update), or None if there is no keyword."""
    body = _PROLOGUE.sub("", query, count=1)
    m = re.match(r"([A-Za-z]+)", body)
    return m.group(1).upper() if m else None
