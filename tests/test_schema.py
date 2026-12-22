"""Schema digest: ontology and shapes files merged with a profile of the data, run on a
real (in-memory) SPARQL engine."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from fakes import RdflibBackend
from nltosparql import schema as S

ONTO = str(Path(__file__).resolve().parents[1] / "ontologies" / "example_ontology.ttl")
EX = "http://example.org/onto#"
PFX = f"@prefix : <{EX}> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"

DATA = PFX + """
:r1 a :Ricercatore ; :nome "Anna" ; :annoNascita "1970" ; :stato "attivo" ; :partecipaA :p1 .
:r2 a :Ricercatore ; :nome "Bruno" ; :annoNascita "1965-1966" ; :stato "attivo" ;
    :partecipaA :p1, :p2 .
:r3 a :Ricercatore ; :nome "Carla" ; :annoNascita "c. 1980" ; :stato "attivo" .
:r4 a :Ricercatore ; :nome "Dario" ; :stato "chiuso" .
:p1 a :Progetto ; :titolo "Alfa" .
:p2 a :Progetto ; :titolo "Beta" .
"""

SHAPES = PFX + """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:RicercatoreShape a sh:NodeShape ; sh:targetClass :Ricercatore ;
  rdfs:comment "Researchers of the lab; former ones have stato chiuso." ;
  sh:property [ sh:path :nome ; sh:name "nome completo" ; sh:minCount 1 ; sh:maxCount 1 ] ,
    [ sh:path :annoNascita ; sh:minCount 1 ; sh:description "Birth year, free form" ] ,
    [ sh:path :email ; sh:datatype xsd:string ] ,
    [ sh:path :partecipaA ; sh:or ( [ sh:class :Progetto ] [ sh:class :Gruppo ] ) ] .
:ProgettoShape a sh:NodeShape ; sh:targetClass :Progetto ;
  sh:property [ sh:path [ sh:inversePath :partecipaA ] ; sh:name "partecipanti" ] .
:GruppoShape a sh:NodeShape ; sh:targetClass :Gruppo .
"""


def build(turtle, tmp_path=None, shapes=None, **kw):
    files = {}
    if shapes is not None:
        path = tmp_path / "shapes.ttl"
        path.write_text(shapes)
        files["shapes_files"] = [str(path)]
    backend = kw.pop("backend", None) or RdflibBackend(turtle)
    return asyncio.run(S.build_schema(backend=backend, **files, **kw))


def pfx(digest):
    return next(p for p, ns in digest.prefixes.items() if ns == EX)


def test_digest_from_file_lists_classes_and_properties():
    digest = asyncio.run(S.build_schema(ontology_files=[ONTO], introspect=False))
    text = digest.text
    assert "Persona" in text and "Ricercatore" in text
    assert "partecipaA" in text and "→" in text
    assert EX in digest.prefixes.values()
    assert "brick" not in digest.prefixes  # only declared or derived prefixes


def test_digest_merges_ontology_shapes_and_data(tmp_path):
    digest = build(DATA, tmp_path, SHAPES, ontology_files=[ONTO])
    text, p = digest.text, pfx(digest)
    # data decides which classes and properties exist
    assert f"- {p}:Ricercatore" in text and "(4)" in text
    assert f"{p}:Studente" not in text  # declared, no instances
    assert f"{p}:email" not in text  # in the shape, never used
    # how often a property is present comes from the data, not from minCount
    assert f'{p}:annoNascita 75% literal in several forms' in text
    assert f'{p}:partecipaA "partecipa a" 50% → {p}:Progetto' in text
    assert 'one of: "attivo" (3), "chiuso" (1)' not in text  # too few repeats to list...
    assert f'{p}:stato literal, e.g. "attivo"' in text
    # shapes give names and notes
    assert f'{p}:nome "nome completo" literal' in text
    assert "Birth year, free form" in text
    assert "Researchers of the lab; former ones have stato chiuso." in text
    assert f'^{p}:partecipaA "partecipanti" ← {p}:Ricercatore' in text
    issues = "\n".join(digest.issues)
    assert f"{p}:Ricercatore.{p}:annoNascita: minCount 1, but only 75%" in issues
    assert f"{p}:Ricercatore.{p}:email: in the shape, not used by the data" in issues
    assert f"{p}:Gruppo: shape target without instances" in issues
    assert f"{p}:Ricercatore: properties used but not in its shapes: {p}:stato" in issues


def test_values_are_listed_when_few_and_repeated():
    data = PFX + "\n".join(f':x{i} a :Opera ; :stato "{s}" .'
                            for i, s in enumerate(["aperto"] * 5 + ["chiuso"] * 3))
    text = build(data).text
    assert 'one of: "aperto" (5), "chiuso" (3)' in text


def test_types_of_superclasses_and_hierarchy_from_the_data():
    data = PFX + "\n".join(f":b{i} a :Libro{' , :Romanzo' if i % 2 else ''} ; :titolo \"T{i}\" ."
                            for i in range(6))
    digest = build(data)
    text, p = digest.text, pfx(digest)
    assert "Instances also have the types of their superclasses" in text
    assert f"- {p}:Libro (6)\n  - {p}:Romanzo (3)" in text
    assert f"{p}:Romanzo: same properties as {p}:Libro." in text


def test_large_classes_are_sampled_and_values_counted_exactly():
    data = PFX + "\n".join(f':x{i:03d} a :Opera ; :stato "{"aperto" if i % 4 else "chiuso"}" .'
                            for i in range(40))
    backend = RdflibBackend(data)
    digest = build(data, backend=backend, sample_size=8)
    assert digest.stats["sampled"] == [EX + "Opera"]
    profile = next(q for q in backend.queries if "OPTIONAL" in q)
    assert profile.count("LIMIT 2 OFFSET") == 4  # evenly spaced windows
    assert 'one of: "aperto" (30), "chiuso" (10)' in digest.text  # exact, not sampled


def test_mixed_format_literals_show_their_forms():
    data = PFX + """:o1 a :Opera ; :data "1999" ; :nome "Anna" .
:o2 a :Opera ; :data "2004" ; :nome "Gian Luca" .
:o3 a :Opera ; :data "2001-2003" ; :nome "Bea" .
:o4 a :Opera ; :data "2017-06-23" ; :nome "Ugo" ; :pagine 100 .
:o5 a :Opera ; :data "1980" ; :nome "Eva" ; :pagine 80 ."""
    text = build(data).text
    assert 'literal in several forms, e.g. "1980", "2001-2003", "2017-06-23"' in text
    assert "Gian Luca" not in text or 'e.g. "Anna"' in text  # names: no forms
    assert "pagine" in text and "several forms, e.g. \"100\"" not in text  # numbers: no forms


def test_untyped_graph_describes_properties():
    data = PFX + ':a :nome "A" ; :amico :b . :b :nome "B" .'
    text = build(data).text
    assert "no rdf:type" in text and ":nome (2)" in text and ":amico (1)" in text


def test_a_failing_query_drops_only_its_part():
    data = PFX + DATA.split("\n", 1)[1]
    digest = build(data, backend=RdflibBackend(data, fail=f"<{EX}Progetto>"))
    assert digest.stats["failed"] and "Progetto" in digest.stats["failed"][0]
    assert f"{pfx(digest)}:Ricercatore:" in digest.text


def test_shapes_without_data(tmp_path):
    path = tmp_path / "shapes.ttl"
    path.write_text(SHAPES)
    digest = asyncio.run(S.build_schema(shapes_files=[str(path)], introspect=False,
                                        read_tbox_from_graph=False))
    p = pfx(digest)
    assert f'{p}:nome "nome completo"' in digest.text
    assert f"{p}:partecipaA → {p}:Progetto, {p}:Gruppo" in digest.text


def test_prefixes_one_per_namespace_callers_first(tmp_path):
    shapes = SHAPES.replace(f"@prefix : <{EX}> .", f"@prefix : <{EX}> . @prefix other: <{EX}> .")
    digest = build(DATA, tmp_path, shapes, prefixes={"o": EX})
    assert [p for p, ns in digest.prefixes.items() if ns == EX] == ["o"]


def test_value_shape():
    assert S.value_shape("2003-05") == "9-9"
    assert S.value_shape("circa 1970") == "a 9"


def test_guess_prefix():
    assert S._guess_prefix("https://www.example.org/ontology#") == "example"
    assert S._guess_prefix("https://ontology.acme.com/core#") == "acme"
    assert S._guess_prefix("http://purl.org/ontology/bibo/") == "bibo"


def test_first_ontology_file_wins_for_the_same_term(tmp_path):
    one, two = tmp_path / "one.ttl", tmp_path / "two.ttl"
    rdfs = "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . " \
           "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    one.write_text(PFX + rdfs + ':Opera a owl:Class ; rdfs:comment "Zeta"@en .')
    two.write_text(PFX + rdfs + ':Opera a owl:Class ; rdfs:comment "Alfa"@en, "Uno"@it .')
    data = PFX + ':o1 a :Opera ; :titolo "T" .'
    assert "- Zeta" in build(data, ontology_files=[str(one), str(two)]).text
    assert "- Alfa" in build(data, ontology_files=[str(two), str(one)]).text
    # the same declarations stored in the graph: `langs` picks the language
    assert "- Uno" in build(two.read_text() + data.split("\n", 1)[1], langs=("it",)).text


def test_same_input_gives_the_same_digest(tmp_path):
    """Also across processes: hash randomization reorders sets and rdflib's results."""
    (tmp_path / "shapes.ttl").write_text(SHAPES + """
:Altro a sh:NodeShape ; sh:targetClass :Ricercatore ; rdfs:comment "Another note." ;
  sh:property [ sh:path :nome ; sh:name "altro nome" ] , [ sh:path :nome ; sh:name "nome" ] .
""")
    (tmp_path / "extra.ttl").write_text(PFX + """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
:Ricercatore a owl:Class ; rdfs:label "A", "B", "C" ; rdfs:comment "uno", "due", "tre" .
""")
    (tmp_path / "data.ttl").write_text(DATA)
    code = f"""
import asyncio, sys
sys.path[:0] = [{str(Path(__file__).parent)!r}, {str(Path(__file__).parents[1])!r}]
from fakes import RdflibBackend
from nltosparql import schema as S
d = asyncio.run(S.build_schema(backend=RdflibBackend(open("data.ttl").read()),
    ontology_files=["extra.ttl", {ONTO!r}], shapes_files=["shapes.ttl"]))
print(d.text, d.issues, d.prefixes)
"""
    runs = [subprocess.Popen([sys.executable, "-c", code], cwd=tmp_path, stdout=subprocess.PIPE,
                             env={**os.environ, "PYTHONHASHSEED": str(seed)}) for seed in range(6)]
    outputs = {run.communicate()[0] for run in runs}
    assert len(outputs) == 1 and b"Ricercatore" in outputs.pop()
