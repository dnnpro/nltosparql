"""Schema digest: a compact text description of a knowledge graph for the model's prompt.

Pasting a whole ontology wastes context and still hides what matters most for writing
queries: which classes have instances, which properties those instances actually use,
what the targets of object properties are, and how literal values look ("1975" as a
string, "Italiana" rather than "Italian"). The digest merges three sources, each optional:

- the ontology (files, or the graph itself): classes, the subclass tree, labels, comments,
  domains and ranges;
- SHACL shapes (files): per class, the properties to use, their names and notes, target
  classes, datatypes, allowed values, patterns, and notes on the class itself;
- the data (introspection): which classes have instances and how many, and for each class
  the properties its instances use, how often, their target classes and literal formats.

The data decides what exists: classes without instances and properties no instance uses are
left out, and how often a property is present comes from the data, not from minCount. The
shapes and the ontology give the meaning (names, notes) and constraints the data cannot
show. Where they disagree, `Schema.issues` says so (a drift report).

Introspection scales with the number of classes, not with the size of the graph: one query
counts the instances of each class, then each class is profiled on a bounded sample of its
instances (`sample_size`, exact for smaller classes, otherwise taken from evenly spaced
windows), plus an exact count of the values of properties with few distinct values. Queries
run concurrently (`concurrency`); one that fails or times out only drops its part.

    schema = await build_schema(kg="my-endpoint", ontology_files=["onto.ttl"],
                                shapes_files=["shapes.ttl"])
    schema.text      # for the prompt
    schema.prefixes  # prefix -> namespace, e.g. for FunctionRegistry(prefixes=...)
    schema.issues    # where shapes or ontology and data disagree
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .sparql.backend import SparqlBackend, endpoint_for, open_client, using_backend

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"
SH = "http://www.w3.org/ns/shacl#"
TYPE = RDF + "type"

WELL_KNOWN = {
    "rdf": RDF, "rdfs": RDFS, "owl": OWL, "xsd": XSD,
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "schema": "http://schema.org/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "dc": "http://purl.org/dc/elements/1.1/",
}
META_NAMESPACES = (RDF, RDFS, OWL, XSD, SH)
CLASS_KINDS = (OWL + "Class", RDFS + "Class")
PROPERTY_KINDS = (OWL + "ObjectProperty", OWL + "DatatypeProperty", RDF + "Property")
TEXT_TYPES = ("", XSD + "string", RDF + "langString")
GENERIC_SEGMENTS = {"", "ontology", "ontologies", "onto", "ont", "schema", "vocab",
                    "vocabulary", "ns", "def", "core", "terms", "www"}
SHORT = 60  # literals up to this length are counted as values; longer ones are text

Q_TBOX = f"""SELECT ?s ?p ?o (LANG(?o) AS ?lang) WHERE {{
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

Q_PROPERTY_COUNTS = "SELECT ?p (COUNT(*) AS ?n) WHERE { ?x ?p ?o } GROUP BY ?p"

# One row per (instance, property, value, type of the value), for a sample of instances.
_PROFILE = """SELECT ?x ?p ?v ?len ?dt ?lang ?t WHERE {{
  {sample}
  ?x ?p ?o .
  OPTIONAL {{ ?o a ?t }}
  BIND(IF(isLiteral(?o), SUBSTR(STR(?o), 1, %d), IF(isIRI(?o), STR(?o), "")) AS ?v)
  BIND(IF(isLiteral(?o), STRLEN(STR(?o)), -1) AS ?len)
  BIND(DATATYPE(?o) AS ?dt)
  BIND(LANG(?o) AS ?lang)
}}""" % SHORT


def _sample(pattern: str, var: str, count: int, size: int, windows: int = 4) -> str:
    """Subquery selecting the subjects to profile: all of them when there are at most
    `size`, else `windows` evenly spaced slices (query engines return subjects in index
    order, so a single LIMIT would profile only the first ones)."""
    if count <= size:
        return f"{{ SELECT DISTINCT {var} WHERE {{ {pattern} }} }}"
    width, step = max(1, size // windows), count // windows
    parts = [f"{{ SELECT DISTINCT {var} WHERE {{ {pattern} }} LIMIT {width} OFFSET {i * step} }}"
             for i in range(windows)]
    return " UNION ".join(parts)


def profile_query(cls: str, count: int, size: int) -> str:
    return _PROFILE.format(sample=_sample(f"?x a <{cls}>", "?x", count, size))


def property_profile_query(prop: str, count: int, size: int) -> str:
    sample = _sample(f"?x <{prop}> ?o0", "?x", count, size)
    return _PROFILE.replace("?x ?p ?o .", f"?x ?p ?o . FILTER(?p = <{prop}>)").format(
        sample=sample)


def values_query(cls: Optional[str], prop: str, k: int) -> str:
    subject = f"?x a <{cls}> ; <{prop}> ?o ." if cls else f"?x <{prop}> ?o ."
    return (f"SELECT ?o (COUNT(*) AS ?n) WHERE {{ {subject} FILTER(isLiteral(?o)) }} "
            f"GROUP BY ?o ORDER BY DESC(?n) ?o LIMIT {k + 1}")


# -- model ---------------------------------------------------------------------------------


@dataclass
class Schema:
    text: str
    prefixes: Dict[str, str]
    issues: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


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
class _PropShape:
    """A SHACL property shape, reduced to what the digest shows."""
    path: str  # property IRI ("" for paths that are not a property or its inverse)
    inverse: bool = False
    path_text: str = ""  # complex paths, as SPARQL
    names: List[Tuple[str, str]] = field(default_factory=list)
    comments: List[Tuple[str, str]] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    datatypes: List[str] = field(default_factory=list)
    values: List[str] = field(default_factory=list)  # sh:in / sh:hasValue
    pattern: str = ""
    bounds: str = ""  # e.g. ">= 1, <= 5"
    min_count: Optional[int] = None
    max_count: Optional[int] = None


@dataclass
class _NodeShape:
    iri: str
    targets: List[str] = field(default_factory=list)
    names: List[Tuple[str, str]] = field(default_factory=list)
    comments: List[Tuple[str, str]] = field(default_factory=list)
    props: List[_PropShape] = field(default_factory=list)


@dataclass
class _Usage:
    """How the sampled instances of a class use one property."""
    subjects: Set[str] = field(default_factory=set)
    multi: Set[str] = field(default_factory=set)  # subjects with more than one value
    iris: int = 0
    untyped: int = 0  # IRI values without an rdf:type
    literals: int = 0
    targets: Counter = field(default_factory=Counter)  # type of the IRI values
    datatypes: Counter = field(default_factory=Counter)
    langs: Counter = field(default_factory=Counter)
    values: Counter = field(default_factory=Counter)  # short literal values
    long: int = 0  # literals longer than SHORT
    max_len: int = 0
    exact: Optional[List[Tuple[str, int]]] = None  # exact value counts (top k + 1)
    forms: List[Tuple[str, int]] = field(default_factory=list)


@dataclass
class _Profile:
    count: int
    sampled: int = 0
    exact: bool = True  # the sample is the whole class
    props: Dict[str, _Usage] = field(default_factory=dict)
    cotypes: Counter = field(default_factory=Counter)  # type -> sampled instances having it


@dataclass
class _Model:
    classes: Dict[str, _Term] = field(default_factory=dict)
    props: Dict[str, _Term] = field(default_factory=dict)
    shapes: Dict[str, List[_NodeShape]] = field(default_factory=lambda: defaultdict(list))
    shape_files: bool = False
    counts: Dict[str, int] = field(default_factory=dict)  # class -> instances
    profiles: Dict[str, _Profile] = field(default_factory=dict)  # "" = untyped graph
    introspected: bool = False
    file_prefixes: Dict[str, str] = field(default_factory=dict)
    failed: List[str] = field(default_factory=list)
    queries: int = 0


# -- reading files -------------------------------------------------------------------------


def _add_triple(model: _Model, s: str, p: str, o: str, lang: str = "") -> None:
    if p == TYPE:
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
        if o not in term.supers and o != s:
            term.supers.append(o)
    elif p == RDFS + "domain" and o not in term.domains:
        term.domains.append(o)
    elif p == RDFS + "range" and o not in term.ranges:
        term.ranges.append(o)


def _rdflib_graph(paths: Iterable[str]):
    try:
        import rdflib
    except ImportError as e:  # pragma: no cover
        raise ImportError("reading ontology or shapes files needs rdflib (pip install rdflib)") \
            from e
    graph = rdflib.Graph(bind_namespaces="none")
    for path in paths:
        graph.parse(str(path))
    return graph


# rdflib returns statements in an order that changes between runs: everything read from a
# graph is sorted, so that the same files always give the same digest.


def _node_key(node) -> Tuple[str, str, str]:
    return type(node).__name__, str(node), getattr(node, "language", None) or ""


def _objects(graph, node, pred) -> list:
    return sorted(graph.objects(node, pred), key=_node_key)


def _value(graph, node, pred):
    return next(iter(_objects(graph, node, pred)), None)


def _keep_prefixes(model: _Model, graph) -> None:
    for prefix, ns in sorted(graph.namespaces()):
        if prefix:
            model.file_prefixes.setdefault(str(prefix), str(ns))


def _read_files(model: _Model, paths: Iterable[str]) -> None:
    """Ontology files, in the given order: where two of them label or describe the same
    term in the same language, the first file wins."""
    from rdflib import BNode, Literal, URIRef
    from rdflib.namespace import OWL as ROWL, RDFS as RRDFS

    graphs = [_rdflib_graph([path]) for path in paths]
    rows = []
    for i, graph in enumerate(graphs):
        for s, p, o in graph:
            if isinstance(s, URIRef) and not isinstance(o, BNode):
                lang = o.language or "" if isinstance(o, Literal) else ""
                rows.append((i, str(s), str(p), str(o), lang))
    # Types first: statements about a term are kept only once its kind is known.
    for _, s, p, o, lang in sorted(rows, key=lambda r: (r[2] != TYPE, r)):
        _add_triple(model, s, p, o, lang)
    for graph in graphs:
        found = set()
        for c, _, r in graph.triples((None, RRDFS.subClassOf, None)):
            if not isinstance(c, URIRef) or not isinstance(r, BNode):
                continue
            prop = _value(graph, r, ROWL.onProperty)
            target = _value(graph, r, ROWL.someValuesFrom) or _value(graph, r, ROWL.allValuesFrom)
            if isinstance(prop, URIRef) and isinstance(target, URIRef):
                found.add((str(c), str(prop), str(target)))
        for c, prop, target in sorted(found):
            _add_restriction(model, c, prop, target)
        _keep_prefixes(model, graph)


def _add_restriction(model: _Model, cls: str, prop: str, target: str) -> None:
    term = model.props.setdefault(prop, _Term(prop))
    if cls not in term.domains:
        term.domains.append(cls)
    if target not in term.ranges:
        term.ranges.append(target)


def _texts(graph, node, *preds) -> List[Tuple[str, str]]:
    from rdflib import Literal
    out = []
    for p in preds:
        for o in _objects(graph, node, p):
            if isinstance(o, Literal):
                out.append((str(o), o.language or ""))
    return out


def _read_shapes(model: _Model, paths: Iterable[str]) -> None:
    """SHACL Core shapes: class targets (sh:targetClass, or a shape that is also a class),
    property shapes (blank or named) with IRI, inverse or other paths, sh:class / sh:datatype
    (also inside sh:or / sh:xone / sh:and, or via sh:node to a shape with a class target),
    sh:in, sh:hasValue, sh:pattern, value bounds, cardinalities, names and descriptions."""
    from rdflib import Namespace, URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import OWL as ROWL, RDF as RRDF, RDFS as RRDFS

    sh = Namespace(SH)
    graph = _rdflib_graph(paths)
    _keep_prefixes(model, graph)
    model.shape_files = True

    def items(node) -> list:
        try:
            return list(Collection(graph, node))
        except Exception:
            return []

    def path_of(node) -> Tuple[str, bool, str]:
        if isinstance(node, URIRef):
            return str(node), False, ""
        inv = _value(graph, node, sh.inversePath)
        if isinstance(inv, URIRef):
            return str(inv), True, ""
        seq = items(node)
        if seq and all(isinstance(x, URIRef) for x in seq):
            return "", False, "/".join(f"<{x}>" for x in seq)
        return "", False, ""

    node_targets: Dict[Any, List[str]] = {}
    shapes = set(graph.subjects(RRDF.type, sh.NodeShape)) | set(graph.subjects(sh.property)) \
        | set(graph.subjects(sh.targetClass))
    for s in sorted(shapes, key=_node_key):
        targets = [str(t) for t in _objects(graph, s, sh.targetClass) if isinstance(t, URIRef)]
        if isinstance(s, URIRef) and ((s, RRDF.type, RRDFS.Class) in graph
                                      or (s, RRDF.type, ROWL.Class) in graph):
            targets.append(str(s))
        node_targets[s] = targets

    def constraints(node, ps: _PropShape, depth: int = 0) -> None:
        for c in _objects(graph, node, sh["class"]):
            if isinstance(c, URIRef) and str(c) not in ps.classes:
                ps.classes.append(str(c))
        for d in _objects(graph, node, sh.datatype):
            if isinstance(d, URIRef) and str(d) not in ps.datatypes:
                ps.datatypes.append(str(d))
        for n in _objects(graph, node, sh.node):
            for t in node_targets.get(n, []):
                if t not in ps.classes:
                    ps.classes.append(t)
        if depth < 2:
            for key in (sh["or"], sh.xone, sh["and"]):
                options = []
                for lst in graph.objects(node, key):
                    option = _PropShape("")
                    for member in items(lst):  # in the order written
                        constraints(member, option, depth + 1)
                    options.append((option.classes, option.datatypes))
                for classes, datatypes in sorted(options):
                    ps.classes += [c for c in classes if c not in ps.classes]
                    ps.datatypes += [d for d in datatypes if d not in ps.datatypes]

    for s, targets in node_targets.items():
        if _value(graph, s, sh.deactivated) is not None and \
                str(_value(graph, s, sh.deactivated)).lower() == "true":
            continue
        shape = _NodeShape(str(s) if isinstance(s, URIRef) else "~", targets=targets,
                           names=_texts(graph, s, sh.name, RRDFS.label),
                           comments=_texts(graph, s, sh.description, RRDFS.comment))
        for b in _objects(graph, s, sh.property):
            path, inverse, text = path_of(_value(graph, b, sh.path))
            if not path and not text:
                continue
            ps = _PropShape(path, inverse, text,
                            names=_texts(graph, b, sh.name, RRDFS.label),
                            comments=_texts(graph, b, sh.description, RRDFS.comment))
            constraints(b, ps)
            ps.values = [str(v) for lst in _objects(graph, b, sh["in"]) for v in items(lst)]
            ps.values += [str(v) for v in _objects(graph, b, sh.hasValue)]
            pattern = _value(graph, b, sh.pattern)
            ps.pattern = str(pattern) if pattern is not None else ""
            bounds = [(sh.minInclusive, ">="), (sh.minExclusive, ">"),
                      (sh.maxInclusive, "<="), (sh.maxExclusive, "<")]
            ps.bounds = ", ".join(f"{op} {_value(graph, b, k)}" for k, op in bounds
                                  if _value(graph, b, k) is not None)
            for key, attr in ((sh.minCount, "min_count"), (sh.maxCount, "max_count")):
                value = _value(graph, b, key)
                if value is not None:
                    setattr(ps, attr, _int(value))
            shape.props.append(ps)
        shape.props.sort(key=repr)  # blank nodes have no stable order: use the content
        for t in targets:
            model.shapes[t].append(shape)
    for of_class in model.shapes.values():  # named shapes by IRI, then the blank ones
        of_class.sort(key=lambda x: (x.iri, repr(x.props), repr(x.comments)))


# -- reading the graph ---------------------------------------------------------------------


def _int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


class _Reader:
    def __init__(self, model: _Model, client: SparqlBackend, concurrency: int,
                 timeout: Optional[int]):
        self.m, self.client, self.timeout = model, client, timeout
        self.gate = asyncio.Semaphore(max(1, concurrency))

    async def select(self, query: str, what: str) -> Optional[List[Dict[str, str]]]:
        """Rows of a query, or None (recorded in model.failed) if it fails."""
        async with self.gate:
            self.m.queries += 1
            try:
                result = await self.client.execute_query(query, timeout=self.timeout)
            except Exception as e:  # network errors, timeouts
                self.m.failed.append(f"{what}: {type(e).__name__}: {e}"[:300])
                return None
        if not result.success:
            self.m.failed.append(f"{what}: {result.error}"[:300])
            return None
        return result.results or []


def _is_meta(iri: str) -> bool:
    return iri.startswith(META_NAMESPACES)


INTEGERS = {XSD + t for t in ("integer", "int", "long", "short", "byte", "nonNegativeInteger",
                              "positiveInteger", "negativeInteger", "nonPositiveInteger",
                              "unsignedInt", "unsignedLong", "unsignedShort", "unsignedByte")}


def _family(datatype: str) -> str:
    """Datatypes that engines report interchangeably (QLever returns xsd:int for
    xsd:integer values) compare as one."""
    return XSD + "integer" if datatype in INTEGERS else datatype


def _numeric(datatype: str) -> bool:
    return bool(datatype) and datatype not in TEXT_TYPES


def value_shape(value: str) -> str:
    """Form of a literal: digit runs become 9, letter runs a ("2003-05" -> "9-9",
    "circa 1970" -> "a 9"): values that differ only in their digits have the same form."""
    return re.sub(r"[^\W\d_]+", "a", re.sub(r"\d+", "9", value))


def _fill_profile(profile: _Profile, rows: List[Dict[str, str]]) -> None:
    seen: Set[Tuple[str, str, str]] = set()
    typed: Set[Tuple[str, str, str]] = set()
    per_subject: Dict[Tuple[str, str], int] = Counter()
    subjects: Set[str] = set()
    for row in rows:
        x, p, v = row.get("x", ""), row.get("p", ""), row.get("v", "")
        if not x or not p:
            continue
        subjects.add(x)
        if p == TYPE:
            if (x, p, v) not in seen:
                seen.add((x, p, v))
                profile.cotypes[v] += 1
            continue
        use = profile.props.setdefault(p, _Usage())
        key = (x, p, v)
        t = row.get("t", "")
        length = _int(row.get("len", -1)) if row.get("len") not in (None, "") else -1
        if key not in seen:
            seen.add(key)
            use.subjects.add(x)
            per_subject[(x, p)] += 1
            if per_subject[(x, p)] == 2:
                use.multi.add(x)
            if length >= 0:
                use.literals += 1
                use.datatypes[row.get("dt", "")] += 1
                if row.get("lang"):
                    use.langs[row["lang"]] += 1
                use.max_len = max(use.max_len, length)
                if length > SHORT:
                    use.long += 1
                elif v:
                    use.values[v] += 1
            elif v:
                use.iris += 1
                if not t:
                    use.untyped += 1
        if t and (x, v, t) not in typed and length < 0:
            typed.add((x, v, t))
            use.targets[t] += 1
    profile.sampled = len(subjects)


def _enumerable(use: _Usage, max_values: int) -> bool:
    """Few distinct short values, each used several times: worth listing them."""
    distinct = len(use.values)
    if use.literals == 0 or use.long or not 0 < distinct <= 5 * max_values \
            or distinct * 3 > use.literals:
        return False
    digits = sum(n for v, n in use.values.items() if any(ch.isdigit() for ch in v))
    return distinct <= max_values or digits * 2 < use.literals


def _find_forms(use: _Usage, max_forms: int = 4) -> None:
    """Short literals that are mostly digits (years, dates, codes, measures) in several
    forms: keep one example per form, since FILTERs written for one form miss the others."""
    if use.long or use.max_len > 40 or len(use.values) < 2:
        return
    if any(_numeric(dt) for dt in use.datatypes):
        return
    total = sum(use.values.values())
    digits = sum(n for v, n in use.values.items() if any(ch.isdigit() for ch in v))
    if digits * 2 < total:
        return
    forms: Dict[str, List[Any]] = {}
    for v, n in sorted(use.values.items()):
        entry = forms.setdefault(value_shape(v), [v, 0])
        entry[1] += n
    if len(forms) >= 2:
        top = sorted(forms.values(), key=lambda x: (-x[1], x[0]))
        use.forms = [(v, n) for v, n in top[:max_forms]]


async def _read_graph(model: _Model, reader: _Reader, tbox: bool, introspect: bool,
                      max_values: int, sample_size: int, max_classes: int) -> None:
    if tbox:
        rows = await reader.select(Q_TBOX, "declared schema") or []
        found = {tuple(row.get(k, "") for k in ("s", "p", "o", "lang")) for row in rows}
        for s, p, o, lang in sorted(found, key=lambda r: (r[1] != TYPE, r)):
            _add_triple(model, s, p, o, lang)
        rows = await reader.select(Q_RESTRICTIONS, "restrictions") or []
        for c, p, v in sorted({(row["c"], row["p"], row["v"]) for row in rows}):
            _add_restriction(model, c, p, v)
    if not introspect:
        return
    rows = await reader.select(Q_CLASS_COUNTS, "class counts")
    if rows is None:
        return
    model.introspected = True
    for row in rows:
        if row.get("c", "").startswith(("http://", "https://", "urn:")):
            model.counts[row["c"]] = _int(row.get("n"))
    data_classes = sorted((c for c, n in model.counts.items() if n > 0 and not _is_meta(c)),
                          key=lambda c: (-model.counts[c], c))[:max_classes]

    async def profile_class(cls: str) -> None:
        count = model.counts[cls]
        rows = await reader.select(profile_query(cls, count, sample_size), f"profile of {cls}")
        if rows is None:
            return
        profile = _Profile(count=count, exact=count <= sample_size)
        _fill_profile(profile, rows)
        model.profiles[cls] = profile
        await _complete(profile, cls)

    async def profile_property(prop: str, count: int, profile: _Profile) -> None:
        rows = await reader.select(property_profile_query(prop, count, sample_size),
                                   f"profile of {prop}")
        if rows is None:
            return
        part = _Profile(count=count, exact=count <= sample_size)
        _fill_profile(part, rows)
        if prop in part.props:
            profile.props[prop] = part.props[prop]
            profile.sampled = max(profile.sampled, part.sampled)
            profile.exact = profile.exact and part.exact
            await _complete(part, None)

    async def _complete(profile: _Profile, cls: Optional[str]) -> None:
        jobs = []
        for p, use in profile.props.items():
            if _enumerable(use, max_values):
                if profile.exact:
                    use.exact = sorted(use.values.items(), key=lambda x: (-x[1], x[0]))
                else:
                    jobs.append((p, use))
            else:
                _find_forms(use)

        async def exact(p: str, use: _Usage) -> None:
            rows = await reader.select(values_query(cls, p, max_values), f"values of {p}")
            if rows is not None:
                use.exact = [(r.get("o", ""), _int(r.get("n"))) for r in rows]
        await asyncio.gather(*(exact(p, u) for p, u in jobs))

    if data_classes:
        await asyncio.gather(*(profile_class(c) for c in data_classes))
        # in a fixed order, not in the order the queries finished
        model.profiles = {c: model.profiles[c] for c in data_classes if c in model.profiles}
        return
    # No typed instances: describe the properties on their own.
    rows = await reader.select(Q_PROPERTY_COUNTS, "property counts") or []
    counts = {r["p"]: _int(r.get("n")) for r in rows if r.get("p") and not _is_meta(r["p"])}
    top = sorted(counts, key=lambda p: (-counts[p], p))[: max_classes]
    profile = _Profile(count=0)
    model.profiles[""] = profile
    await asyncio.gather(*(profile_property(p, counts[p], profile) for p in top))
    for p, use in profile.props.items():
        use.subjects = set()  # shares are meaningless without classes
    model.counts.update({f"#prop:{p}": counts[p] for p in top})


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
        self.by_ns = sorted(((ns, p) for p, ns in prefixes.items()),
                            key=lambda x: (-len(x[0]), x[1]))

    def __call__(self, iri: str) -> str:
        for ns, prefix in self.by_ns:
            if iri.startswith(ns) and re.fullmatch(r"[A-Za-z_][\w.-]*", iri[len(ns):] or "-"):
                return f"{prefix}:{iri[len(ns):]}"
        return f"<{iri}>"


# -- merging -------------------------------------------------------------------------------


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


def _pct(n: int, of: int) -> str:
    if not of or n >= of:
        return ""
    share = 100 * n / of
    return "<1%" if share < 1 else f"{share:.0f}%"


class _View:
    """The merged picture: which classes to show, their tree, and per class the properties
    with their description from data, shapes and ontology."""

    def __init__(self, model: _Model, max_values: int):
        self.m, self.max_values = model, max_values
        self.supers = self._supers()
        self.with_data = {c for c, p in model.profiles.items() if c}
        self.instances = {c for c, n in model.counts.items()
                          if n > 0 and not _is_meta(c) and not c.startswith("#prop:")}
        self.shown = self._shown()

    # hierarchy -----------------------------------------------------------------------

    def _supers(self) -> Dict[str, List[str]]:
        """Declared superclasses, plus those the data implies: when (nearly) every instance
        of A is also typed B and B has more instances, B is a superclass of A."""
        out = {c: list(t.supers) for c, t in self.m.classes.items()}
        for c, prof in self.m.profiles.items():
            if not c or not prof.sampled:
                continue
            known = set(self.ancestors_of(c, out))
            for t, n in sorted(prof.cotypes.items()):
                if t != c and not _is_meta(t) and t not in known and \
                        n >= 0.95 * prof.sampled and self.m.counts.get(t, 0) > prof.count:
                    out.setdefault(c, []).append(t)
        return out

    def ancestors_of(self, c: str, supers: Optional[Dict[str, List[str]]] = None) -> List[str]:
        supers = self.supers if supers is None else supers
        out: List[str] = []
        frontier = list(supers.get(c, []))
        while frontier:
            a = frontier.pop(0)
            if a not in out and a != c:
                out.append(a)
                frontier += supers.get(a, [])
        return out

    def ancestors(self, c: str) -> List[str]:
        return self.ancestors_of(c)

    def _shown(self) -> Set[str]:
        """Classes with instances, plus the empty superclasses that group some (not most) of
        them: chain links and roots above nearly everything are left out."""
        if not self.m.introspected:
            return {c for c in self.m.classes if not _is_meta(c)} | set(self.m.shapes)
        base = set(self.instances)
        cover: Dict[str, Set[str]] = defaultdict(set)
        for c in base:
            cover[c].add(c)
            for a in self.ancestors(c):
                if not _is_meta(a):
                    cover[a].add(c)
        referenced = self.referenced()
        shown = set(base)
        for a, covered in cover.items():
            if a in base or a not in referenced or len(covered) < 2:
                continue
            # a chain link: one direct child already groups everything a groups
            if not any(a in self.supers.get(k, []) and cover[k] == covered for k in cover):
                shown.add(a)
        return shown

    def referenced(self) -> Set[str]:
        """Classes the ontology or the shapes use to describe properties the data uses
        (domains, ranges, sh:class): groupings meant for querying, unlike upper-ontology
        classes that only organize the hierarchy."""
        used = {p for pr in self.m.profiles.values() for p in pr.props}
        out: Set[str] = set()
        for p in used:
            term = self.m.props.get(p)
            if term:
                out |= set(term.domains) | set(term.ranges)
        for shapes in self.m.shapes.values():
            for shape in shapes:
                for ps in shape.props:
                    if ps.path in used:
                        out |= set(ps.classes)
        return out

    def parents(self, c: str) -> List[str]:
        """Nearest shown ancestors (skipping the hidden ones)."""
        out: List[str] = []
        frontier = list(self.supers.get(c, []))
        seen: Set[str] = set()
        while frontier:
            a = frontier.pop(0)
            if a in seen or a == c:
                continue
            seen.add(a)
            if a in self.shown:
                if a not in out:
                    out.append(a)
            else:
                frontier += self.supers.get(a, [])
        # drop a parent that is an ancestor of another parent; the main parent (first) is
        # one with instances, else one in the class's own namespace
        out = [p for p in out if not any(p in self.ancestors(q) for q in out if q != p)]
        return sorted(out, key=lambda p: (p not in self.instances,
                                          namespace_of(p) != namespace_of(c),
                                          -self.m.counts.get(p, 0), p))

    def materialized(self) -> Optional[bool]:
        """True if instances also carry the types of their superclasses, False if they do
        not, None if mixed or unknown."""
        ratios = []
        for c, prof in self.m.profiles.items():
            if not c or not prof.sampled:
                continue
            for a in self.ancestors(c):
                if a in self.instances:
                    ratios.append(prof.cotypes.get(a, 0) / prof.sampled)
        if not ratios:
            return None if self.m.introspected else False
        if all(r >= 0.95 for r in ratios):
            return True
        if all(r < 0.05 for r in ratios):
            return False
        return None

    # shapes --------------------------------------------------------------------------

    def node_shapes(self, c: str) -> List[_NodeShape]:
        """Shapes that apply to the instances of c (theirs first, then inherited)."""
        out = list(self.m.shapes.get(c, []))
        for a in self.ancestors(c):
            out += [s for s in self.m.shapes.get(a, []) if s not in out]
        return out

    def prop_shape(self, c: str, p: str, inverse: bool = False) -> Optional[_PropShape]:
        for shape in self.node_shapes(c):
            for ps in shape.props:
                if ps.path == p and ps.inverse == inverse:
                    return ps
        return None

    def class_note(self, c: str, langs: Tuple[str, ...]) -> str:
        for shape in self.m.shapes.get(c, []):
            text = _pick(shape.comments, langs)
            if text:
                return text
        return ""

    def targets(self, use: _Usage) -> List[str]:
        """Target classes, most used first; a class is dropped when one of its ancestors is
        listed with at least as many values (instances also typed with the superclass)."""
        ranked = sorted(((t, n) for t, n in use.targets.items() if not _is_meta(t)),
                        key=lambda x: (-x[1], x[0]))
        out = []
        for t, n in ranked:
            if any(a in use.targets and use.targets[a] >= n for a in self.ancestors(t)):
                continue
            out.append(t)
        return out

    # drift ---------------------------------------------------------------------------

    def issues(self, name) -> List[str]:
        if not self.m.introspected:
            return []
        out: List[str] = []
        data = {c for c in self.instances}
        if self.m.shape_files:
            for c in sorted(data, key=lambda c: (-self.m.counts[c], c)):
                if not self.node_shapes(c):
                    out.append(f"{name(c)} ({self.m.counts[c]}): instances, but no shape")
            for c in sorted(self.m.shapes):
                if c not in data and not _is_meta(c):
                    out.append(f"{name(c)}: shape target without instances")
        if self.m.classes:
            for c in sorted(data, key=lambda c: (-self.m.counts[c], c)):
                if c not in self.m.classes:
                    out.append(f"{name(c)} ({self.m.counts[c]}): instances, but not declared "
                               "in the ontology")
        for c in sorted(self.m.shapes):
            prof = self.m.profiles.get(c)
            if prof is None or not prof.sampled:
                continue
            below = [k for k, pr in self.m.profiles.items() if k and c in self.ancestors(k)]
            for shape in self.m.shapes[c]:
                for ps in shape.props:
                    if not ps.path:
                        continue
                    label = f"{name(c)}.{'^' if ps.inverse else ''}{name(ps.path)}"
                    if ps.inverse:
                        if not any(c in self.targets(u) or c in u.targets
                                   for pr in self.m.profiles.values()
                                   for q, u in pr.props.items() if q == ps.path):
                            out.append(f"{label}: in the shape, not used by the data")
                        continue
                    use = prof.props.get(ps.path)
                    used_below = any(ps.path in self.m.profiles[k].props for k in below)
                    if use is None:
                        if not used_below:
                            out.append(f"{label}: in the shape, not used by the data")
                        continue
                    n, of = len(use.subjects), prof.sampled
                    if ps.min_count and n < of:
                        out.append(f"{label}: minCount {ps.min_count}, but only "
                                   f"{_pct(n, of)} of the instances have it")
                    if ps.max_count == 1 and use.multi:
                        out.append(f"{label}: maxCount 1, but {len(use.multi)} sampled "
                                   "instances have several values")
                    if ps.datatypes and use.datatypes:
                        found = {_family(d) for d in use.datatypes if d}
                        wanted = {_family(d) for d in ps.datatypes}
                        if found - wanted:
                            shape_dt = ", ".join(name(d) for d in sorted(wanted))
                            data_dt = ", ".join(name(d) for d in sorted(found))
                            out.append(f"{label}: datatype {shape_dt} in the shape, {data_dt} "
                                       "in the data")
                    if ps.classes and use.targets:
                        allowed = set(ps.classes)
                        stray = [t for t in self.targets(use)
                                 if t not in allowed and not allowed & set(self.ancestors(t))]
                        if stray:
                            allowed_txt = ", ".join(name(x) for x in ps.classes)
                            stray_txt = ", ".join(name(x) for x in stray[:3])
                            out.append(f"{label}: sh:class {allowed_txt}, but values are also "
                                       f"{stray_txt}")
        if self.m.shape_files:
            reported: Dict[str, Set[str]] = {}
            for c in sorted(data, key=lambda c: (-self.m.counts[c], c)):
                prof = self.m.profiles.get(c)
                if not prof or not self.node_shapes(c):
                    continue
                missing = [p for p in sorted(prof.props) if not _is_meta(p)
                           and self.prop_shape(c, p) is None]
                reported[c] = set(missing)
                missing = [p for p in missing if not any(
                    p in reported.get(a, set()) for a in self.ancestors(c))]
                if missing:
                    out.append(f"{name(c)}: properties used but not in its shapes: "
                               + ", ".join(name(p) for p in missing))
        return out


# -- rendering -----------------------------------------------------------------------------


class _Renderer:
    def __init__(self, view: _View, prefixes: Dict[str, str], langs: Tuple[str, ...],
                 comment_chars: int, note_chars: int, max_props: int):
        self.v, self.m = view, view.m
        self.name, self.langs = _Namer(prefixes), langs
        self.comment_chars, self.note_chars, self.max_props = comment_chars, note_chars, max_props
        self.said: Set[Tuple[str, str]] = set()  # (property, note) already shown

    def label(self, iri: str, extra: Optional[List[Tuple[str, str]]] = None) -> str:
        term = self.m.classes.get(iri) or self.m.props.get(iri)
        texts = (extra or []) + (term.labels if term else [])
        lab = _pick(texts, self.langs)
        local = re.split(r"[#/]", iri)[-1]
        return f" {_q(lab)}" if lab and lab.lower() != local.lower() else ""

    def comment(self, iri: str) -> str:
        term = self.m.classes.get(iri) or self.m.props.get(iri)
        text = _pick(term.comments, self.langs) if term and self.comment_chars else ""
        return f" - {_short(text, self.comment_chars)}" if text else ""

    def class_tree(self) -> List[str]:
        shown = self.v.shown
        counts = self.m.counts
        children: Dict[str, List[str]] = defaultdict(list)
        roots: List[str] = []
        others: Dict[str, List[str]] = {}
        for c in sorted(shown):
            parents = self.v.parents(c)
            if parents:
                children[parents[0]].append(c)
                others[c] = parents[1:]
            else:
                roots.append(c)
        lines: List[str] = []

        def key(x: str) -> Tuple[int, str]:
            return (-counts.get(x, 0), x)

        def walk(c: str, depth: int, seen: Set[str]) -> None:
            if c in seen:
                return
            seen.add(c)
            n = f" ({counts[c]})" if self.m.introspected and counts.get(c) else ""
            also = others.get(c) or []
            extra = (" (also " + ", ".join(self.name(o) for o in also) + ")") if also else ""
            lines.append(f"{'  ' * depth}- {self.name(c)}{self.label(c)}{n}{extra}"
                         f"{self.comment(c)}")
            for child in sorted(children.get(c, []), key=key):
                walk(child, depth + 1, seen)

        seen: Set[str] = set()
        for r in sorted(roots, key=key):
            walk(r, 0, seen)
        return lines

    def literal(self, use: _Usage, ps: Optional[_PropShape]) -> str:
        dts = [d for d, _ in sorted(use.datatypes.items(), key=lambda x: (-x[1], x[0])) if d]
        dt = dts[0] if dts else ""
        dtn = f" {self.name(dt)}" if dt and dt not in (XSD + "string", RDF + "langString") else ""
        langs = sorted(use.langs)
        lang = (" @" + ", @".join(langs[:4])) if langs else ""
        if use.exact:
            k = self.v.max_values
            shown = ", ".join(f"{_q(v)} ({n})" for v, n in use.exact[:k])
            kind = "most frequent" if len(use.exact) > k else "one of"
            return f"literal{dtn}{lang}, {kind}: {shown}"
        if use.forms:
            shown = ", ".join(f"{_q(_short(v, 30))}" for v, _ in use.forms)
            return f"literal{dtn}{lang} in several forms, e.g. {shown}"
        if use.long and use.long * 2 >= use.literals:
            return f"long text{lang} (up to {use.max_len} chars)"
        example = min(use.values.items(), key=lambda x: (-x[1], x[0]))[0] if use.values else ""
        text = f"literal{dtn}{lang}"
        if ps and ps.pattern:
            text += f" matching {_q(ps.pattern)}"
        if ps and ps.bounds:
            text += f" ({ps.bounds})"
        return text + (f", e.g. {_q(_short(example, 50))}" if example else "")

    def prop_line(self, c: str, p: str, use: _Usage, sampled: int) -> str:
        ps = self.v.prop_shape(c, p)
        names = ps.names if ps else []
        parts = [f"  {self.name(p)}{self.label(p, names)}"]
        share = _pct(len(use.subjects), sampled) if use.subjects else ""
        if share:
            parts.append(share)
        if use.iris and use.iris >= use.literals:
            targets = self.v.targets(use)
            if not targets and ps and ps.classes:
                targets = ps.classes
            if targets:
                parts.append("→ " + ", ".join(self.name(t) for t in targets[:3]))
            else:
                parts.append("→ IRI")
        if use.literals and use.literals > use.iris:
            parts.append(self.literal(use, ps))
        # A note is shown once per property: the shape's for this class, else the
        # ontology's comment the first time the property appears.
        note = _pick(ps.comments, self.langs) if ps and self.comment_chars else ""
        if not note and self.comment_chars:
            term = self.m.props.get(p)
            note = _pick(term.comments, self.langs) if term else ""
        if note and (p, note) in self.said:
            note = ""
        elif note:
            self.said.add((p, note))
        line = " ".join(parts)
        return line + (f" - {_short(note, self.comment_chars)}" if note else "")

    def inverse_lines(self, c: str) -> List[str]:
        """Inverse paths of c's shapes that the data uses (as forward links to c)."""
        lines = []
        for shape in self.v.node_shapes(c):
            for ps in shape.props:
                if not ps.inverse:
                    continue
                sources = sorted(k for k, pr in self.m.profiles.items() if k and ps.path in pr.props
                                 and (c in pr.props[ps.path].targets
                                      or c in self.v.targets(pr.props[ps.path])))
                if sources:
                    lab = _pick(ps.names, self.langs)
                    lines.append(f"  ^{self.name(ps.path)}{' ' + _q(lab) if lab else ''} ← "
                                 + ", ".join(self.name(s) for s in sources[:3]))
        return lines

    def properties(self) -> List[str]:
        lines: List[str] = []
        listed: Dict[str, Set[str]] = {}
        order = sorted((c for c in self.m.profiles if c),
                       key=lambda x: (-self.m.counts.get(x, 0), x))
        for c in order:
            prof = self.m.profiles[c]
            props = {p: u for p, u in prof.props.items() if not _is_meta(p) or
                     p in (RDFS + "label", RDFS + "comment")}
            note = self.v.class_note(c, self.langs) if self.note_chars else ""
            term = self.m.classes.get(c)
            if note and term and note.strip() == _pick(term.comments, self.langs).strip():
                note = ""
            note = f" {_short(note, self.note_chars)}" if note else ""
            if not props:
                if note:
                    lines.append(f"{self.name(c)}:{note}")
                continue
            like = next((a for a in self.v.ancestors(c) if a in listed
                         and set(props) <= listed[a]), None)
            if like:
                lines.append(f"{self.name(c)}: same properties as {self.name(like)}."
                             + note)
                continue
            listed[c] = set(props)
            lines.append(f"{self.name(c)}:{note}")
            ranked = sorted(props.items(), key=lambda x: (-len(x[1].subjects), x[0]))
            for p, use in ranked[: self.max_props]:
                lines.append(self.prop_line(c, p, use, prof.sampled))
            if len(ranked) > self.max_props:
                lines.append(f"  … {len(ranked) - self.max_props} more")
            lines += self.inverse_lines(c)
        untyped = self.m.profiles.get("")
        if untyped:
            for p, use in sorted(untyped.props.items(),
                                 key=lambda x: (-self.m.counts.get(f"#prop:{x[0]}", 0), x[0])):
                uses = self.m.counts.get(f"#prop:{p}", 0)
                lines.append(self.prop_line("", p, use, 0).replace(
                    f"  {self.name(p)}", f"  {self.name(p)} ({uses})", 1))
        return lines

    def declared_properties(self) -> List[str]:
        """Without data: properties from the shapes, else by declared domain."""
        lines: List[str] = []
        for c in sorted(self.m.shapes):
            lines.append(f"{self.name(c)}:")
            seen = set()
            for shape in self.v.node_shapes(c):
                for ps in shape.props:
                    key = (ps.path, ps.inverse, ps.path_text)
                    if key in seen:
                        continue
                    seen.add(key)
                    path = ps.path_text or (("^" if ps.inverse else "") + self.name(ps.path))
                    lab = _pick(ps.names, self.langs) or (self.label(ps.path).strip().strip('"')
                                                          if ps.path else "")
                    bits = [f"  {path}" + (f" {_q(lab)}" if lab else "")]
                    if ps.classes:
                        bits.append("→ " + ", ".join(self.name(x) for x in ps.classes[:3]))
                    elif ps.datatypes:
                        bits.append("literal " + ", ".join(self.name(x) for x in ps.datatypes))
                    if ps.values:
                        bits.append("one of: " + ", ".join(_q(v) for v in ps.values[:12]))
                    if ps.pattern:
                        bits.append(f"matching {_q(ps.pattern)}")
                    note = _pick(ps.comments, self.langs) if self.comment_chars else ""
                    lines.append(" ".join(bits) + (f" - {_short(note, self.comment_chars)}"
                                                   if note else ""))
        by_domain: Dict[str, List[str]] = defaultdict(list)
        in_shapes = {ps.path for shapes in self.m.shapes.values() for s in shapes
                     for ps in s.props}
        for p, term in self.m.props.items():
            if p in in_shapes:
                continue
            for d in term.domains or ["(no declared domain)"]:
                by_domain[d].append(p)
        for d in sorted(by_domain):
            lines.append(f"{self.name(d) if d.startswith('http') else d}:")
            for p in sorted(by_domain[d]):
                term = self.m.props[p]
                rng = (" → " + ", ".join(self.name(r) for r in term.ranges[:3])
                       if term.ranges else "")
                lines.append(f"  {self.name(p)}{self.label(p)}{rng}{self.comment(p)}")
        return lines


def render(view: _View, prefixes: Dict[str, str], *, langs: Tuple[str, ...] = ("en", ""),
           comment_chars: int = 100, note_chars: int = 300, max_props: int = 25) -> str:
    m = view.m
    r = _Renderer(view, prefixes, langs, comment_chars, note_chars, max_props)
    used_ns = {namespace_of(i) for i in view.shown}
    used_ns |= {namespace_of(p) for pr in m.profiles.values() for p in pr.props}
    used_ns |= {namespace_of(t) for pr in m.profiles.values() for u in pr.props.values()
                for t in u.targets}
    if not m.introspected:
        used_ns |= {namespace_of(p) for p in m.props}
        used_ns |= {namespace_of(ps.path) for ss in m.shapes.values() for s in ss
                    for ps in s.props if ps.path}
    lines = ["Prefixes:"]
    lines += [f"  PREFIX {p}: <{ns}>" for p, ns in prefixes.items()
              if ns in used_ns or p in ("rdf", "rdfs", "xsd")]
    lines.append("")
    if view.shown:
        materialized = view.materialized()
        head = "Classes (number of instances)." if m.introspected else "Classes."
        if materialized:
            note = ("Instances also have the types of their superclasses: ?x a <Class> "
                    "includes the instances of its subclasses.")
        else:  # not, partly, or unknown: the pattern that works in every case
            note = ("To include the instances of subclasses, match "
                    "?x a/rdfs:subClassOf* <Class>.")
        lines.append(f"{head} {note}")
        lines += r.class_tree()
        lines.append("")
    if m.introspected and any(m.profiles.values()):
        if "" in m.profiles:
            lines.append("The instances have no rdf:type. Properties (number of uses; → class "
                         "of the values, or the format of the literal values):")
        else:
            lines.append("Properties of the instances of each class: n% = share of the "
                         "instances that have it (no % = all of them; below 100% use OPTIONAL "
                         "unless the question requires it); → class of the values, or the "
                         "format of the literal values.")
        lines += r.properties()
    else:
        lines.append("Properties by class (→ class of the values):")
        lines += r.declared_properties()
    return "\n".join(lines).rstrip() + "\n"


async def build_schema(
    *,
    kg: str = "generic",
    backend: Optional[SparqlBackend] = None,
    ontology_files: Iterable[str] = (),
    shapes_files: Iterable[str] = (),
    read_tbox_from_graph: Optional[bool] = None,
    introspect: bool = True,
    prefixes: Optional[Dict[str, str]] = None,
    max_values: int = 12,
    langs: Tuple[str, ...] = ("en", ""),
    comment_chars: int = 100,
    note_chars: int = 300,
    max_props: int = 25,
    max_chars: int = 20000,
    sample_size: int = 2000,
    max_classes: int = 60,
    concurrency: int = 4,
    timeout: Optional[int] = 60,
) -> Schema:
    """Build the digest. The declared schema comes from `ontology_files` and, unless
    `read_tbox_from_graph` is False (default: only when no ontology files are given), from
    the graph; `shapes_files` are SHACL shapes. `prefixes` are kept as given; missing ones
    are derived from the namespaces. With `introspect`, up to `max_classes` classes (the
    largest) are profiled on samples of `sample_size` instances."""
    started = time.perf_counter()
    files, shape_files = list(ontology_files), list(shapes_files)
    model = _Model()
    if files:
        _read_files(model, files)
    if shape_files:
        _read_shapes(model, shape_files)
    tbox = (not files) if read_tbox_from_graph is None else read_tbox_from_graph
    if tbox or introspect:
        with using_backend(backend):
            url = endpoint_for(kg)
            if not url:
                raise ValueError(f"Unknown knowledge graph: {kg}")
            async with open_client(url) as client:
                reader = _Reader(model, client, concurrency, timeout)
                await _read_graph(model, reader, tbox, introspect, max_values, sample_size,
                                  max_classes)
    view = _View(model, max_values)
    namespaces = {namespace_of(i) for i in list(model.classes) + list(model.props)
                  + [c for c in model.counts if not c.startswith("#prop:")]
                  + [p for pr in model.profiles.values() for p in pr.props]
                  + list(model.shapes)
                  + [ps.path for ss in model.shapes.values() for sh in ss for ps in sh.props
                     if ps.path]}
    given: Dict[str, str] = {}
    for p, ns in list((prefixes or {}).items()) + list(model.file_prefixes.items()):
        if p and p not in given and ns not in given.values():
            given[p] = ns
    all_prefixes = _prefixes(namespaces, given)
    options = dict(langs=langs, comment_chars=comment_chars, note_chars=note_chars,
                   max_props=max_props)
    text = render(view, all_prefixes, **options)
    # Over budget: drop property comments, then shorten class notes, then fewer properties.
    for change in ({"comment_chars": 0}, {"note_chars": 120}, {"max_props": 12}):
        if len(text) <= max_chars:
            break
        options.update(change)
        text = render(view, all_prefixes, **options)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n… (schema truncated)\n"
    stats = {"seconds": round(time.perf_counter() - started, 2), "queries": model.queries,
             "failed": list(model.failed),
             "profiled": sorted(c for c in model.profiles if c),
             "sampled": sorted(c for c, p in model.profiles.items() if c and not p.exact)}
    return Schema(text=text, prefixes=all_prefixes, issues=view.issues(_Namer(all_prefixes)),
                  stats=stats)
