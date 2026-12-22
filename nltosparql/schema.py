"""Schema digest: a compact text description of a knowledge graph for the model's prompt.

Pasting a whole ontology wastes context and still hides what matters most for writing
queries: which classes have instances, which properties those instances actually use,
what the targets of object properties are, and how literal values look ("1975" as a
string, "Italiana" rather than "Italian"). The digest combines:

- the declared schema (classes, properties, labels, comments, subclass links, domains,
  ranges, owl:someValuesFrom/allValuesFrom restrictions), read from ontology files or from
  the graph itself;
- usage statistics from the graph (introspection): instance counts, properties used per
  class, object-property targets, literal formats and, for properties with few distinct
  values, the values themselves.

    schema = await build_schema(kg="my-endpoint", ontology_files=["onto.ttl"])
    schema.text      # for the prompt
    schema.prefixes  # prefix -> namespace, e.g. for FunctionRegistry(prefixes=...)

Introspection runs a handful of aggregate queries over the whole graph: cheap for graphs
of up to a few million triples, to be switched off (introspect=False) for very large ones.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .sparql.backend import SparqlBackend, endpoint_for, open_client, using_backend

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"

WELL_KNOWN = {
    "rdf": RDF, "rdfs": RDFS, "owl": OWL, "xsd": XSD,
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "schema": "http://schema.org/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "dc": "http://purl.org/dc/elements/1.1/",
}
META_NAMESPACES = (RDF, RDFS, OWL, XSD)
CLASS_KINDS = (OWL + "Class", RDFS + "Class")
PROPERTY_KINDS = (OWL + "ObjectProperty", OWL + "DatatypeProperty", RDF + "Property")
GENERIC_SEGMENTS = {"", "ontology", "ontologies", "onto", "ont", "schema", "vocab",
                    "vocabulary", "ns", "def", "core", "terms", "www"}

Q_TBOX = f"""SELECT ?s ?p ?o WHERE {{
  VALUES ?k {{ {" ".join(f"<{k}>" for k in CLASS_KINDS + PROPERTY_KINDS)} }}
  ?s a ?k . ?s ?p ?o .
  FILTER(?p IN (<{RDF}type>, <{RDFS}label>, <{RDFS}comment>, <{RDFS}subClassOf>,
                <{RDFS}subPropertyOf>, <{RDFS}domain>, <{RDFS}range>, <{OWL}inverseOf>))
  FILTER(isIRI(?s) && !isBlank(?o))
}}"""

Q_RESTRICTIONS = f"""SELECT ?c ?p ?v WHERE {{
  ?c <{RDFS}subClassOf> ?r . ?r <{OWL}onProperty> ?p .
  {{ ?r <{OWL}someValuesFrom> ?v }} UNION {{ ?r <{OWL}allValuesFrom> ?v }}
  FILTER(isIRI(?c) && isIRI(?v))
}}"""

Q_CLASS_COUNTS = "SELECT ?c (COUNT(DISTINCT ?x) AS ?n) WHERE { ?x a ?c } GROUP BY ?c"

Q_CLASS_PROPS = f"""SELECT ?c ?p (COUNT(DISTINCT ?x) AS ?n) WHERE {{
  ?x a ?c . ?x ?p ?o . FILTER(?p != <{RDF}type>)
}} GROUP BY ?c ?p"""

Q_TARGETS = """SELECT ?c ?p ?t (COUNT(*) AS ?n) WHERE {
  ?x a ?c . ?x ?p ?o . ?o a ?t
} GROUP BY ?c ?p ?t"""

Q_LITERALS = """SELECT ?p (COUNT(DISTINCT ?o) AS ?d) (COUNT(?o) AS ?n) (SAMPLE(?o) AS ?ex)
  (MAX(STRLEN(STR(?o))) AS ?len) (SAMPLE(DATATYPE(?o)) AS ?dt) WHERE {
  ?s ?p ?o . FILTER(isLiteral(?o) && STRLEN(STR(?o)) > 0)
} GROUP BY ?p"""


@dataclass
class Schema:
    text: str
    prefixes: Dict[str, str]


@dataclass
class _Term:
    iri: str
    kind: str = ""
    labels: List[Tuple[str, str]] = field(default_factory=list)  # (text, lang)
    comments: List[Tuple[str, str]] = field(default_factory=list)
    supers: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    ranges: List[str] = field(default_factory=list)


@dataclass
class _Model:
    classes: Dict[str, _Term] = field(default_factory=dict)
    props: Dict[str, _Term] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)  # class -> instances
    class_props: Dict[str, Dict[str, int]] = field(default_factory=lambda: defaultdict(dict))
    # (class, property) -> target class -> count
    targets: Dict[Tuple[str, str], Dict[str, int]] = field(
        default_factory=lambda: defaultdict(dict))
    literals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    values: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    # property -> [(example, count)], one per value shape, when values come in several shapes
    shapes: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    introspected: bool = False


# -- reading -------------------------------------------------------------------------------


def _add_triple(model: _Model, s: str, p: str, o: str, lang: str = "") -> None:
    if p == RDF + "type":
        if o in CLASS_KINDS:
            model.classes.setdefault(s, _Term(s, kind=o))
        elif o in PROPERTY_KINDS:
            term = model.props.setdefault(s, _Term(s))
            if not term.kind or o != RDF + "Property":
                term.kind = o
        return
    term = model.classes.get(s) or model.props.get(s)
    if term is None:
        # Statements may come before the type: keep them on a provisional term.
        term = model.props.setdefault(s, _Term(s)) if p in (
            RDFS + "domain", RDFS + "range", RDFS + "subPropertyOf") else \
            model.classes.setdefault(s, _Term(s)) if p == RDFS + "subClassOf" else None
        if term is None:
            return
    if p == RDFS + "label":
        term.labels.append((o, lang))
    elif p == RDFS + "comment":
        term.comments.append((o, lang))
    elif p in (RDFS + "subClassOf", RDFS + "subPropertyOf"):
        if o not in term.supers:
            term.supers.append(o)
    elif p == RDFS + "domain" and o not in term.domains:
        term.domains.append(o)
    elif p == RDFS + "range" and o not in term.ranges:
        term.ranges.append(o)


def _read_files(model: _Model, paths: Iterable[str]) -> None:
    try:
        import rdflib
    except ImportError as e:  # pragma: no cover
        raise ImportError("reading ontology files needs rdflib (pip install rdflib)") from e
    from rdflib import BNode, Literal, URIRef
    from rdflib.namespace import OWL as ROWL, RDFS as RRDFS

    graph = rdflib.Graph(bind_namespaces="none")
    for path in paths:
        graph.parse(str(path))
    for s, p, o in graph:
        if not isinstance(s, URIRef) or isinstance(o, BNode):
            continue
        lang = o.language or "" if isinstance(o, Literal) else ""
        _add_triple(model, str(s), str(p), str(o), lang)
    for c, _, r in graph.triples((None, RRDFS.subClassOf, None)):
        if not isinstance(c, URIRef) or not isinstance(r, BNode):
            continue
        prop = graph.value(r, ROWL.onProperty)
        target = graph.value(r, ROWL.someValuesFrom) or graph.value(r, ROWL.allValuesFrom)
        if isinstance(prop, URIRef) and isinstance(target, URIRef):
            _add_restriction(model, str(c), str(prop), str(target))
    for prefix, ns in graph.namespaces():
        if prefix:
            model.__dict__.setdefault("file_prefixes", {})[str(prefix)] = str(ns)


def _add_restriction(model: _Model, cls: str, prop: str, target: str) -> None:
    term = model.props.setdefault(prop, _Term(prop))
    if cls not in term.domains:
        term.domains.append(cls)
    if target not in term.ranges:
        term.ranges.append(target)


async def _select(client: SparqlBackend, query: str) -> List[Dict[str, str]]:
    result = await client.execute_query(query)
    if not result.success:
        raise RuntimeError(f"schema query failed: {result.error}")
    return result.results or []


def _int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


async def _read_graph(model: _Model, client: SparqlBackend, tbox: bool, introspect: bool,
                      max_values: int) -> None:
    if tbox:
        for row in await _select(client, Q_TBOX):
            _add_triple(model, row.get("s", ""), row.get("p", ""), row.get("o", ""))
        for row in await _select(client, Q_RESTRICTIONS):
            _add_restriction(model, row["c"], row["p"], row["v"])
    if not introspect:
        return
    model.introspected = True
    for row in await _select(client, Q_CLASS_COUNTS):
        model.counts[row["c"]] = _int(row.get("n"))
    for row in await _select(client, Q_CLASS_PROPS):
        model.class_props[row["c"]][row["p"]] = _int(row.get("n"))
    for row in await _select(client, Q_TARGETS):
        model.targets[(row["c"], row["p"])][row["t"]] = _int(row.get("n"))
    for row in await _select(client, Q_LITERALS):
        model.literals[row["p"]] = {"distinct": _int(row.get("d")), "uses": _int(row.get("n")),
                                    "example": row.get("ex", ""),
                                    "max_len": _int(row.get("len")), "datatype": row.get("dt", "")}
    # Properties with few distinct short values: list them (the most frequent ones when
    # there are more than max_values, up to 5 * max_values distinct).
    few = [p for p, info in model.literals.items()
           if 0 < info["distinct"] <= 5 * max_values and info["max_len"] <= 60
           and info["distinct"] * 2 <= info["uses"]]
    if few:
        query = (f"SELECT ?p ?o (COUNT(*) AS ?n) WHERE {{ VALUES ?p {{ "
                 f"{' '.join(f'<{p}>' for p in few)} }} ?s ?p ?o . FILTER(isLiteral(?o)) }} "
                 f"GROUP BY ?p ?o")
        values: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        for row in await _select(client, query):
            values[row["p"]].append((row.get("o", ""), _int(row.get("n"))))
        model.values = {p: sorted(v, key=lambda x: (-x[1], x[0]))[:max_values]
                        for p, v in values.items()}
    await _read_shapes(model, client, set(few))


def value_shape(value: str) -> str:
    """Form of a literal: digits become 9, letter runs a ("2003-05" -> "9999-99")."""
    return re.sub(r"[^\W\d_]+", "a", re.sub(r"\d", "9", value))


async def _read_shapes(model: _Model, client: SparqlBackend, listed: Set[str],
                       max_rows: int = 20000, max_shapes: int = 4) -> None:
    """For short literals that are mostly digits (years, dates, codes, measures) and come in
    several forms, keep one example per form: FILTERs written for one form miss the others."""
    props = {p for p, info in model.literals.items()
             if p not in listed and 0 < info["max_len"] <= 40 and info["distinct"] > 1}
    if not props:
        return
    query = (f"SELECT ?p ?o (COUNT(*) AS ?n) WHERE {{ VALUES ?p {{ "
             f"{' '.join(f'<{p}>' for p in sorted(props))} }} ?s ?p ?o . FILTER(isLiteral(?o)) }} "
             f"GROUP BY ?p ?o LIMIT {max_rows}")
    by_prop: Dict[str, Dict[str, List[Any]]] = defaultdict(dict)
    digits: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for row in await _select(client, query):
        if row.get("p") not in props:
            continue
        value, n = row.get("o", ""), _int(row.get("n"))
        tally = digits[row["p"]]
        tally[0] += n * any(ch.isdigit() for ch in value)
        tally[1] += n
        entry = by_prop[row["p"]].setdefault(value_shape(value), [value, 0])
        entry[1] += n
    for p, shapes in by_prop.items():
        with_digits, total = digits[p]
        if len(shapes) < 2 or with_digits * 2 < total:
            continue
        top = sorted(shapes.values(), key=lambda x: (-x[1], x[0]))
        model.shapes[p] = [(v, n) for v, n in top[:max_shapes]]


# -- prefixes ------------------------------------------------------------------------------


def namespace_of(iri: str) -> str:
    cut = max(iri.rfind("#"), iri.rfind("/"))
    return iri[: cut + 1] if cut > 0 else iri


def _guess_prefix(ns: str) -> str:
    """A short prefix for a namespace: its last meaningful path segment, else the main
    part of the host name."""
    m = re.match(r"^[a-z]+://([^/#]+)(.*)$", ns)
    if not m:
        return "ns"
    host, path = m.group(1), m.group(2)
    for seg in reversed([s for s in re.split(r"[/#]", path) if s]):
        seg = re.sub(r"[^A-Za-z0-9]", "", seg).lower()
        if seg and seg not in GENERIC_SEGMENTS and not seg.isdigit() and len(seg) <= 12:
            return seg
    parts = [p for p in host.split(".") if p not in ("www", "data", "w3id", "purl")]
    name = parts[-2] if len(parts) >= 2 else (parts[0] if parts else "ns")
    return re.sub(r"[^A-Za-z0-9]", "", name).lower() or "ns"


def _prefixes(namespaces: Iterable[str], given: Dict[str, str]) -> Dict[str, str]:
    out = dict(given)
    known = set(out.values())
    for prefix, ns in WELL_KNOWN.items():
        if prefix not in out and ns not in known:
            out[prefix] = ns
            known.add(ns)
    for ns in sorted(set(namespaces)):
        if ns in known or not ns.startswith(("http://", "https://")):
            continue
        base = _guess_prefix(ns)
        prefix, i = base, 2
        while prefix in out:
            prefix, i = f"{base}{i}", i + 1
        out[prefix] = ns
        known.add(ns)
    return out


class _Namer:
    def __init__(self, prefixes: Dict[str, str]):
        self.by_ns = sorted(((ns, p) for p, ns in prefixes.items()), key=lambda x: -len(x[0]))

    def __call__(self, iri: str) -> str:
        for ns, prefix in self.by_ns:
            if iri.startswith(ns) and re.fullmatch(r"[A-Za-z_][\w.-]*", iri[len(ns):] or "-"):
                return f"{prefix}:{iri[len(ns):]}"
        return f"<{iri}>"


# -- rendering -----------------------------------------------------------------------------


def _pick(texts: List[Tuple[str, str]], langs: Tuple[str, ...]) -> str:
    for lang in langs:
        for text, tl in texts:
            if tl == lang:
                return text
    return texts[0][0] if texts else ""


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _q(text: str) -> str:
    return '"' + str(text).replace('"', '\\"') + '"'


def _is_meta(iri: str) -> bool:
    return iri.startswith(META_NAMESPACES)


class _Renderer:
    def __init__(self, model: _Model, prefixes: Dict[str, str], langs: Tuple[str, ...],
                 comment_chars: int, max_props: int):
        self.m, self.name, self.langs = model, _Namer(prefixes), langs
        self.comment_chars, self.max_props = comment_chars, max_props
        self.prefixes = prefixes

    def label(self, iri: str) -> str:
        term = self.m.classes.get(iri) or self.m.props.get(iri)
        lab = _pick(term.labels, self.langs) if term else ""
        local = re.split(r"[#/]", iri)[-1]
        return f" {_q(lab)}" if lab and lab.lower() != local.lower() else ""

    def comment(self, iri: str) -> str:
        term = self.m.classes.get(iri) or self.m.props.get(iri)
        text = _pick(term.comments, self.langs) if term and self.comment_chars else ""
        return f" - {_short(text, self.comment_chars)}" if text else ""

    def shown_classes(self) -> Set[str]:
        classes = {c for c in self.m.classes if not _is_meta(c)}
        if not self.m.introspected:
            return classes
        used = {c for c, n in self.m.counts.items() if n > 0 and not _is_meta(c)}
        shown = set(used)
        # keep declared ancestors of used classes, so the hierarchy stays readable
        frontier = list(used)
        while frontier:
            c = frontier.pop()
            for sup in (self.m.classes.get(c).supers if c in self.m.classes else []):
                if sup in self.m.classes and sup not in shown and not _is_meta(sup):
                    shown.add(sup)
                    frontier.append(sup)
        return shown

    def ancestors(self, c: str) -> List[str]:
        out: List[str] = []
        frontier = list(self.m.classes[c].supers) if c in self.m.classes else []
        while frontier:
            a = frontier.pop(0)
            if a not in out and a != c:
                out.append(a)
                frontier += self.m.classes[a].supers if a in self.m.classes else []
        return out

    def class_tree(self, shown: Set[str]) -> List[str]:
        children: Dict[str, List[str]] = defaultdict(list)
        roots = []
        for c in sorted(shown):
            parents = [s for s in (self.m.classes[c].supers if c in self.m.classes else [])
                       if s in shown and s != c]
            if parents:
                children[parents[0]].append(c)
            else:
                roots.append(c)
        lines: List[str] = []

        def walk(c: str, depth: int, seen: Set[str]) -> None:
            if c in seen:
                return
            seen.add(c)
            count = self.m.counts.get(c)
            extra = ""
            if c in self.m.classes:
                others = [s for s in self.m.classes[c].supers[1:] if s in shown]
                if others:
                    extra = " (also " + ", ".join(self.name(o) for o in others) + ")"
            n = f" ({count})" if self.m.introspected and count else ""
            lines.append(f"{'  ' * depth}- {self.name(c)}{self.label(c)}{n}{extra}"
                         f"{self.comment(c)}")
            for child in sorted(children.get(c, []), key=lambda x: (-self.m.counts.get(x, 0), x)):
                walk(child, depth + 1, seen)

        seen: Set[str] = set()
        for r in sorted(roots, key=lambda x: (-self.m.counts.get(x, 0), x)):
            walk(r, 0, seen)
        return lines

    def describe_prop(self, c: str, p: str) -> str:
        parts = []
        targets = self.m.targets.get((c, p)) or {}
        lit = self.m.literals.get(p)
        if targets:
            top = sorted(targets.items(), key=lambda x: (-x[1], x[0]))[:3]
            parts.append("→ " + ", ".join(self.name(c) for c, _ in top if not _is_meta(c)))
        elif p in self.m.props and self.m.props[p].ranges and not lit:
            parts.append("→ " + ", ".join(self.name(r) for r in self.m.props[p].ranges[:3]))
        if lit:
            vals = self.m.values.get(p)
            dt = lit.get("datatype") or ""
            dtn = f" {self.name(dt)}" if dt and dt != XSD + "string" else ""
            if vals:
                shown = ", ".join(f"{_q(v)} ({n})" for v, n in vals)
                more = lit["distinct"] - len(vals)
                kind = f"most frequent of {lit['distinct']}" if more > 0 else "one of"
                parts.append(f"literal{dtn}, {kind}: {shown}")
            elif p in self.m.shapes:
                shown = ", ".join(f"{_q(_short(v, 30))} ({n})" for v, n in self.m.shapes[p])
                parts.append(f"literal{dtn} in several forms, e.g. {shown}")
            elif lit["max_len"] > 200:
                parts.append(f"long text (up to {lit['max_len']} chars)")
            else:
                parts.append(f"literal{dtn}, e.g. {_q(_short(lit['example'], 50))}")
        return " ".join(parts)

    def properties_by_class(self, shown: Set[str]) -> List[str]:
        lines: List[str] = []
        if self.m.introspected:
            listed: Dict[str, Set[str]] = {}
            for c in sorted(shown, key=lambda x: (-self.m.counts.get(x, 0), x)):
                props = self.m.class_props.get(c) or {}
                if not props:
                    continue
                like = next((a for a in self.ancestors(c) if a in listed
                             and set(props) <= listed[a]), None)
                if like:
                    lines.append(f"{self.name(c)}: same properties as {self.name(like)}")
                    continue
                listed[c] = set(props)
                lines.append(f"{self.name(c)}:")
                ranked = sorted(props.items(), key=lambda x: (-x[1], x[0]))
                for p, n in ranked[: self.max_props]:
                    lines.append(f"  {self.name(p)}{self.label(p)} ({n}) "
                                 f"{self.describe_prop(c, p)}"
                                 .rstrip())
                if len(ranked) > self.max_props:
                    lines.append(f"  … {len(ranked) - self.max_props} more")
            return lines
        by_domain: Dict[str, List[str]] = defaultdict(list)
        for p, term in self.m.props.items():
            for d in term.domains or ["(no declared domain)"]:
                by_domain[d].append(p)
        for d in sorted(by_domain):
            lines.append(f"{self.name(d) if d.startswith('http') else d}:")
            for p in sorted(by_domain[d]):
                term = self.m.props[p]
                rng = (" → " + ", ".join(self.name(r) for r in term.ranges[:3])) if term.ranges else ""
                lines.append(f"  {self.name(p)}{self.label(p)}{rng}{self.comment(p)}")
        return lines


def render(model: _Model, prefixes: Dict[str, str], *, langs: Tuple[str, ...] = ("en", ""),
           comment_chars: int = 100, max_props: int = 25) -> str:
    r = _Renderer(model, prefixes, langs, comment_chars, max_props)
    shown = r.shown_classes()
    used_ns = {namespace_of(i) for i in shown}
    used_ns |= {namespace_of(p) for c in shown for p in (model.class_props.get(c) or {})}
    used_ns |= {namespace_of(p) for p in model.props} if not model.introspected else set()
    lines = ["Prefixes:"]
    lines += [f"  PREFIX {p}: <{ns}>" for p, ns in prefixes.items()
              if ns in used_ns or p in ("rdf", "rdfs", "xsd")]
    lines.append("")
    if model.introspected:
        lines.append("Classes (number of instances). There is no inference: to include "
                     "subclasses, match ?x a/rdfs:subClassOf* <Class>.")
    else:
        lines.append("Classes. There is no inference: to include subclasses, match "
                     "?x a/rdfs:subClassOf* <Class>.")
    lines += r.class_tree(shown)
    lines.append("")
    if model.introspected:
        lines.append("Properties used by the instances of each class (number of instances "
                     "using it; → target class, or the format of the literal values):")
    else:
        lines.append("Properties by declared domain (→ declared range):")
    lines += r.properties_by_class(shown)
    return "\n".join(lines).rstrip() + "\n"


async def build_schema(
    *,
    kg: str = "generic",
    backend: Optional[SparqlBackend] = None,
    ontology_files: Iterable[str] = (),
    read_tbox_from_graph: Optional[bool] = None,
    introspect: bool = True,
    prefixes: Optional[Dict[str, str]] = None,
    max_values: int = 12,
    langs: Tuple[str, ...] = ("en", ""),
    comment_chars: int = 100,
    max_props: int = 25,
    max_chars: int = 20000,
) -> Schema:
    """Build the digest. The declared schema comes from `ontology_files` and, unless
    `read_tbox_from_graph` is False (default: only when no files are given), from the
    graph. `prefixes` are kept as given; missing ones are derived from the namespaces."""
    files = list(ontology_files)
    model = _Model()
    if files:
        _read_files(model, files)
    tbox = (not files) if read_tbox_from_graph is None else read_tbox_from_graph
    if tbox or introspect:
        with using_backend(backend):
            url = endpoint_for(kg)
            if not url:
                raise ValueError(f"Unknown knowledge graph: {kg}")
            async with open_client(url) as client:
                await _read_graph(model, client, tbox, introspect, max_values)
    namespaces = {namespace_of(i) for i in list(model.classes) + list(model.props)
                  + list(model.counts)
                  + [p for d in model.class_props.values() for p in d]}
    given = {**getattr(model, "file_prefixes", {}), **(prefixes or {})}
    given = {p: ns for p, ns in given.items() if p}
    all_prefixes = _prefixes(namespaces, given)
    text = render(model, all_prefixes, langs=langs, comment_chars=comment_chars,
                  max_props=max_props)
    if len(text) > max_chars and comment_chars:
        text = render(model, all_prefixes, langs=langs, comment_chars=0, max_props=max_props)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n… (schema truncated)\n"
    return Schema(text=text, prefixes=all_prefixes)
