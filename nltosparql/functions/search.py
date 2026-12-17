"""Search functions for exploring knowledge graphs."""

from typing import Dict, List, Optional, Any
from .base import BaseFunction, FunctionDefinition, FunctionParameter, FunctionResult
from ..settings import load_config
from ..sparql.backend import endpoint_for, open_client
from ..sparql.text import READ_FORMS, query_form


class SearchEntityFunction(BaseFunction):
    """Search for entities in a knowledge graph."""

    builds_sparql = True
    
    # Predicates searched as labels, besides any predicate whose local name is
    # name/title/label/prefLabel/altLabel. Hosts may extend `label_predicates`.
    STANDARD_LABELS = [
        "http://www.w3.org/2000/01/rdf-schema#label",
        "http://www.w3.org/2004/02/skos/core#prefLabel",
        "http://www.w3.org/2004/02/skos/core#altLabel",
        "http://schema.org/name",
        "http://xmlns.com/foaf/0.1/name",
        "http://purl.org/dc/terms/title",
        "http://purl.org/dc/elements/1.1/title",
    ]
    LABEL_LOCAL_NAMES = "[#/](name|title|label|prefLabel|altLabel)$"
    MAX_LITERAL_CHARS = 120

    def __init__(self, label_predicates: Optional[List[str]] = None):
        super().__init__(
            name="search_entity",
            description=(
                "Find entities whose name or label contains the text (case-insensitive). "
                "Returns IRI, label and type. Use it to get the IRI of a named thing."
            ),
        )
        self.label_predicates: List[str] = list(label_predicates or [])

    def search_sparql(self, text: str, limit: int, mode: str) -> str:
        """The lookup query. `text` is already escaped for a string literal."""
        if mode == "label":
            preds = ", ".join(f"<{p}>" for p in self.STANDARD_LABELS + self.label_predicates)
            match = (f'FILTER(?p IN ({preds}) || '
                     f'REGEX(STR(?p), "{self.LABEL_LOCAL_NAMES}", "i"))')
        else:
            match = f"FILTER(STRLEN(STR(?l)) <= {self.MAX_LITERAL_CHARS})"
        return f"""SELECT ?entity (SAMPLE(?l) AS ?label) (SAMPLE(?t) AS ?type) (SAMPLE(?p) AS ?prop) WHERE {{
  {{ SELECT DISTINCT ?entity ?l ?p WHERE {{
      ?entity ?p ?l .
      FILTER(isLiteral(?l))
      {match}
      FILTER(CONTAINS(LCASE(STR(?l)), LCASE("{text}")))
  }} LIMIT {int(limit) * 5} }}
  OPTIONAL {{ ?entity a ?t }}
}}
GROUP BY ?entity
LIMIT {int(limit)}"""
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="query",
                    type="string",
                    description="Search query for entities",
                    required=True
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of results to return (default: 10)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        query = kwargs.get("query")
        limit = kwargs.get("limit", 10)
        
        if not query:
            return FunctionResult(
                success=False,
                error="Missing required parameter: query"
            )
        
        try:
            # For Wikidata, use the Wikidata Search API
            if kg == "wikidata":
                from ..sparql.wikidata_search_client import WikidataSearchClient
                
                async with WikidataSearchClient() as wikidata_client:
                    # Search for entities
                    search_results = await wikidata_client.search_entities(
                        query=query,
                        limit=limit,
                        search_type="item"
                    )
                    
                    if search_results:
                        # Format results
                        formatted_results = []
                        for result in search_results:
                            # Convert Wikidata ID to full URI
                            entity_uri = f"http://www.wikidata.org/entity/{result.id}"
                            
                            formatted_results.append({
                                'entity': entity_uri,
                                'label': result.label,
                                'description': result.description,
                                'wikidata_id': result.id,
                                'url': result.url,
                                'concepturi': result.concepturi
                            })
                        
                        return FunctionResult(
                            success=True,
                            result={
                                'count': len(formatted_results),
                                'results': formatted_results,
                                'message': f'Found {len(formatted_results)} entities'
                            }
                        )
                    else:
                        return FunctionResult(
                            success=True,
                            result={
                                'count': 0,
                                'results': [],
                                'message': 'No entities found'
                            }
                        )
            
            # Other knowledge graphs: match labels first, any short literal as a fallback.
            endpoint_url = endpoint_for(kg)
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            async with open_client(endpoint_url) as client:
                for mode in ("label", "literal"):
                    result = await client.execute_query(
                        self.search_sparql(query, limit, mode)
                    )
                    if not result.success:
                        return FunctionResult(success=False, error=result.error)
                    if result.results:
                        break
            rows = result.results or []
            found = [
                {
                    "entity": row.get("entity", ""),
                    "label": row.get("label", ""),
                    "type": row.get("type", ""),
                    "matched_property": row.get("prop", ""),
                }
                for row in rows
            ]
            out = {"count": len(found), "results": found}
            if not found:
                out["message"] = "No entities found"
            elif mode == "literal":
                out["message"] = ("No label matched; these entities have a short literal "
                                  "value containing the text (see matched_property)")
            return FunctionResult(success=True, result=out)

        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Search failed: {str(e)}"
            )


class SearchPropertyFunction(BaseFunction):
    """Search for properties in a knowledge graph."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="search_property",
            description="Search for properties (predicates) in a knowledge graph"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="query",
                    type="string",
                    description="Search query for properties",
                    required=True
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of results to return (default: 10)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        query = kwargs.get("query")
        limit = kwargs.get("limit", 10)
        
        if not query:
            return FunctionResult(
                success=False,
                error="Missing required parameter: query"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            # Search for properties
            search_query = f"""
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
            
            SELECT DISTINCT ?property ?label ?description WHERE {{
              {{
                # Search for properties with standard label properties
                ?property rdfs:label|skos:altLabel ?label .
                FILTER(CONTAINS(LCASE(STR(?label)), LCASE("{query}")))
               
              }} UNION {{
                # Search for properties where any property has a literal value matching the query
                ?property ?prop ?literal .
                FILTER(CONTAINS(LCASE(STR(?literal)), LCASE("{query}")))
                # Get label from standard properties if available, otherwise use the literal
                OPTIONAL {{ ?property rdfs:label ?std_label . }}
                OPTIONAL {{ ?property skos:altLabel ?std_label . }}
                BIND(COALESCE(?std_label, ?literal) AS ?label)
              }} UNION {{
                # Search in the property URI itself
                ?s ?property ?o .
                FILTER(CONTAINS(LCASE(STR(?property)), LCASE("{query}")))
                OPTIONAL {{ ?property rdfs:label ?label . }}
                OPTIONAL {{ ?property skos:altLabel ?label . }}
              }}
              OPTIONAL {{ ?property rdfs:comment ?description . }}
              FILTER(STRSTARTS(STR(?property), "http://www.w3.org/1999/02/22-rdf-syntax-ns#") = false)
            }}
            LIMIT {limit}
            """
            
            async with open_client(endpoint_url) as client:
                result = await client.execute_query(search_query)
                
                if result.success and result.results:
                    # Format results
                    formatted_results = []
                    for row in result.results:
                        property_uri = row.get('property', '')
                        label = row.get('label', '')
                        description = row.get('description', '')
                        
                        # Extract property ID from URI if possible
                        property_id = ''
                        if '/prop/direct/' in property_uri:
                            property_id = property_uri.split('/prop/direct/')[-1]
                        else:
                            # Try to get the last part of the URI
                            parts = property_uri.rstrip('/').split('/')
                            if parts:
                                property_id = parts[-1]
                        
                        formatted_results.append({
                            'property': property_uri,
                            'label': label,
                            'description': description,
                            'property_id': property_id
                        })
                    
                    return FunctionResult(
                        success=True,
                        result={
                            'count': len(formatted_results),
                            'results': formatted_results
                        }
                    )
                else:
                    return FunctionResult(
                        success=True,
                        result={
                            'count': 0,
                            'results': [],
                            'message': 'No properties found'
                        }
                    )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Search failed: {str(e)}"
            )


class ListTriplesFunction(BaseFunction):
    """List triples from a knowledge graph with constraints."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="list_triples",
            description="List triples from a knowledge graph with optional constraints"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="subject",
                    type="string",
                    description="Subject IRI (optional)",
                    required=False
                ),
                FunctionParameter(
                    name="property",
                    type="string",
                    description="Property IRI (optional)",
                    required=False
                ),
                FunctionParameter(
                    name="object",
                    type="string",
                    description="Object IRI or literal (optional)",
                    required=False
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of triples to return (default: 10)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        subject = kwargs.get("subject")
        property_ = kwargs.get("property")
        object_ = kwargs.get("object")
        limit = kwargs.get("limit", 10)
        
        # At least one constraint should be provided
        if not subject and not property_ and not object_:
            return FunctionResult(
                success=False,
                error="At least one of subject, property, or object must be provided"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            # Build SPARQL query with constraints
            # Start with basic triple pattern
            where_clause = "?s ?p ?o"
            
            # Add FILTER statements for constraints
            filters = []
            
            if subject:
                filters.append(f"FILTER(?s = <{subject}>)")
            
            if property_:
                filters.append(f"FILTER(?p = <{property_}>)")
            
            if object_:
                # Check if object is an IRI or literal
                if object_.startswith("http://") or object_.startswith("https://"):
                    filters.append(f"FILTER(?o = <{object_}>)")
                else:
                    filters.append(f'FILTER(?o = "{object_}")')
            
            # Combine query parts and filters
            if filters:
                where_clause += " . " + " . ".join(filters)
            
            query = f"""
            SELECT ?s ?p ?o WHERE {{
              {where_clause}
            }}
            LIMIT {limit}
            """
            
            async with open_client(endpoint_url) as client:
                result = await client.execute_query(query)
                
                if result.success:
                    # Format results
                    formatted_results = []
                    for row in result.results:
                        formatted_results.append({
                            'subject': row.get('s', ''),
                            'property': row.get('p', ''),
                            'object': row.get('o', '')
                        })
                    
                    return FunctionResult(
                        success=True,
                        result={
                            'count': len(formatted_results),
                            'triples': formatted_results
                        }
                    )
                else:
                    return FunctionResult(
                        success=False,
                        error=f"Query failed: {result.error}"
                    )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"List triples failed: {str(e)}"
            )


class ExecuteQueryFunction(BaseFunction):
    """Execute a SPARQL query on a knowledge graph."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="execute_query",
            description="Execute a SPARQL query on a knowledge graph and return results"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="sparql",
                    type="string",
                    description="SPARQL query to execute",
                    required=True
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of rows to return (default: all)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        sparql = kwargs.get("sparql")
        limit = kwargs.get("limit")
        
        if not sparql:
            return FunctionResult(
                success=False,
                error="Missing required parameter: sparql"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            form = query_form(sparql)
            if form not in READ_FORMS:
                return FunctionResult(
                    success=False,
                    error=f"Only SELECT, ASK, CONSTRUCT or DESCRIBE queries can be run (got {form or 'no query keyword'})"
                )

            # Apply limit if specified
            query = sparql
            if limit and "LIMIT" not in query.upper():
                query = f"{query} LIMIT {limit}"
            
            async with open_client(endpoint_url) as client:
                result = await client.execute_query(query)
                
                if result.success:
                    rows = result.results or []
                    columns = result.columns or []
                    max_rows = int((load_config().get('functions') or {}).get('max_query_rows', 20))
                    out = {
                        'columns': columns,
                        'rows': rows[:max_rows],
                        'count': len(rows),
                        'execution_time': result.execution_time
                    }
                    if len(rows) > max_rows:
                        out['note'] = f"showing the first {max_rows} of {len(rows)} rows"
                    return FunctionResult(
                        success=True,
                        result=out
                    )
                else:
                    return FunctionResult(
                        success=False,
                        error=f"Query execution failed: {result.error}"
                    )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Execute query failed: {str(e)}"
            )
