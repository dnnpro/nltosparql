"""Schema exploration functions for knowledge graphs."""

from typing import Dict, List, Optional, Any
from .base import BaseFunction, FunctionDefinition, FunctionParameter, FunctionResult
from ..sparql.backend import endpoint_for, open_client


class GetEntityPropertiesFunction(BaseFunction):
    """Get all properties of an entity with their values."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="get_entity_properties",
            description="Get all properties of an entity with example values"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="entity",
                    type="string",
                    description="Entity IRI",
                    required=True
                ),
                FunctionParameter(
                    name="limit_per_property",
                    type="integer",
                    description="Maximum example values per property (default: 3)",
                    required=False
                ),
                FunctionParameter(
                    name="property_filter",
                    type="string",
                    description="Optional filter for property names/labels (e.g., 'label', 'description')",
                    required=False
                ),
                FunctionParameter(
                    name="keywords",
                    type="string",
                    description="Comma-separated keywords to filter properties (only include if label contains at least one keyword)",
                    required=False
                ),
                FunctionParameter(
                    name="include_unlabeled",
                    type="boolean",
                    description="Include properties without labels (default: false to save tokens)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        entity = kwargs.get("entity")
        limit_per_property = kwargs.get("limit_per_property", 3)
        property_filter = kwargs.get("property_filter")
        keywords = kwargs.get("keywords", "")
        include_unlabeled = kwargs.get("include_unlabeled", False)
        
        # Convert limit_per_property to integer if it's a string
        if isinstance(limit_per_property, str):
            try:
                limit_per_property = int(limit_per_property)
            except ValueError:
                limit_per_property = 3
        
        # Convert include_unlabeled to boolean if it's a string
        if isinstance(include_unlabeled, str):
            include_unlabeled = include_unlabeled.lower() in ('true', '1', 'yes')
        
        # Parse keywords into a list
        keywords_list = []
        if keywords:
            if isinstance(keywords, str):
                keywords_list = [k.strip().lower() for k in keywords.split(',') if k.strip()]
            elif isinstance(keywords, list):
                keywords_list = [k.lower() if isinstance(k, str) else str(k).lower() for k in keywords]
        
        if not entity:
            return FunctionResult(
                success=False,
                error="Missing required parameter: entity"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            # First, get all distinct properties for the entity
            # Use higher limit to include properties with few values (like population, capital)
            properties_query = f"""
            SELECT DISTINCT ?property (COUNT(?value) as ?value_count) WHERE {{
              <{entity}> ?property ?value .
            }}
            GROUP BY ?property
            ORDER BY DESC(?value_count)
            LIMIT 500
            """
            
            async with open_client(endpoint_url) as client:
                # Get properties
                properties_result = await client.execute_query(properties_query)
                
                if not properties_result.success or not properties_result.results:
                    return FunctionResult(
                        success=True,
                        result={
                            'entity': entity,
                            'properties': [],
                            'total_properties': 0,
                            'message': 'No properties found for entity'
                        }
                    )
                
                # For Wikidata, use the Wikidata API to get property labels
                property_labels = {}
                if kg == "wikidata":
                    from ..sparql.wikidata_search_client import WikidataSearchClient
                    
                    # Extract property IDs from URIs (e.g., http://www.wikidata.org/prop/direct/P47 -> P47)
                    property_ids = []
                    for prop_row in properties_result.results:
                        prop_uri = prop_row.get('property', '')
                        if '/prop/direct/' in prop_uri:
                            prop_id = prop_uri.split('/prop/direct/')[-1]
                            property_ids.append(prop_id)
                    
                    # Fetch labels for all properties using Wikidata API
                    if property_ids:
                        # Get labels in batch using wbgetentities
                        async with WikidataSearchClient() as wikidata_client:
                            for prop_id in property_ids[:200]:  # Limit to 200 properties
                                try:
                                    info = await wikidata_client.get_entity_info(prop_id)
                                    if info and 'labels' in info:
                                        label = info['labels'].get('en', {}).get('value', '')
                                        description = info.get('descriptions', {}).get('en', {}).get('value', '')
                                        property_labels[prop_id] = {
                                            'label': label,
                                            'description': description
                                        }
                                except Exception:
                                    pass
                else:
                    # For non-Wikidata knowledge graphs, fetch property labels using SPARQL
                    # Extract property URIs
                    property_uris = []
                    for prop_row in properties_result.results:
                        prop_uri = prop_row.get('property', '')
                        if prop_uri:
                            property_uris.append(prop_uri)
                    
                    # Fetch labels for properties using SPARQL
                    if property_uris:
                        # Build a query to get labels for all properties
                        # Use UNION to search for rdfs:label, skos:altLabel, or any literal value
                        prop_uris_str = " ".join([f"<{uri}>" for uri in property_uris])
                        labels_query = f"""
                        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                        PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
                        
                        SELECT ?property ?label WHERE {{
                          {{ ?property rdfs:label ?label . }}
                          UNION {{ ?property skos:altLabel ?label . }}
                          FILTER(?property IN ({prop_uris_str}))
                        }}
                        """
                        
                        labels_result = await client.execute_query(labels_query)
                        if labels_result.success and labels_result.results:
                            for row in labels_result.results:
                                prop_uri = row.get('property', '')
                                label = row.get('label', '')
                                if prop_uri and label:
                                    property_labels[prop_uri] = label
                        
                        # For properties without labels, use the local name from the URI
                        for prop_uri in property_uris:
                            if prop_uri not in property_labels:
                                # Extract local name from URI (e.g., http://example.org/onto#nome -> nome)
                                if '#' in prop_uri:
                                    local_name = prop_uri.split('#')[-1]
                                elif '/' in prop_uri:
                                    local_name = prop_uri.rstrip('/').split('/')[-1]
                                else:
                                    local_name = prop_uri
                                property_labels[prop_uri] = local_name
                
                # Get property details and example values for each property
                properties_with_details = []
                
                for prop_row in properties_result.results:
                    prop_uri = prop_row.get('property', '')
                    value_count = int(prop_row.get('value_count', '0')) if prop_row.get('value_count', '0').isdigit() else 0
                    
                    # Extract property ID for label lookup
                    prop_id = ''
                    if '/prop/direct/' in prop_uri:
                        prop_id = prop_uri.split('/prop/direct/')[-1]
                    
                    # Get label from Wikidata API (if available) or use property_labels for non-Wikidata
                    label = ''
                    if kg == "wikidata":
                        if prop_id in property_labels:
                            label = property_labels[prop_id].get('label', '')
                    else:
                        # For non-Wikidata, use the property URI as key
                        label = property_labels.get(prop_uri, '')
                    
                    # Skip if property filter is specified and doesn't match
                    if property_filter and property_filter.lower() not in label.lower():
                        continue
                    
                    # Skip properties without labels unless explicitly requested
                    if not include_unlabeled and not label:
                        continue
                    
                    # Filter by keywords if specified (only include if label contains at least one keyword)
                    if keywords_list:
                        label_lower = label.lower()
                        if not any(kw in label_lower for kw in keywords_list):
                            continue
                    
                    # Get example values
                    examples_query = f"""
                    SELECT ?value WHERE {{
                      <{entity}> <{prop_uri}> ?value .
                    }}
                    LIMIT {limit_per_property}
                    """
                    
                    examples_result = await client.execute_query(examples_query)
                    examples = []
                    if examples_result.success and examples_result.results:
                        for ex_row in examples_result.results:
                            examples.append(ex_row.get('value', ''))
                    
                    properties_with_details.append({
                        'property': prop_uri,
                        'wikidata_id': prop_id,
                        'label': label,
                        'value_count': value_count,
                        'examples': examples
                    })
                
                return FunctionResult(
                    success=True,
                    result={
                        'entity': entity,
                        'properties': properties_with_details,
                        'total_properties': len(properties_with_details)
                    }
                )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Get entity properties failed: {str(e)}"
            )


class FindRelationshipPathsFunction(BaseFunction):
    """Find relationship paths between two entities."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="find_relationship_paths",
            description="Find how two entities are connected in the knowledge graph"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="entity1",
                    type="string",
                    description="First entity IRI",
                    required=True
                ),
                FunctionParameter(
                    name="entity2",
                    type="string",
                    description="Second entity IRI",
                    required=True
                ),
                FunctionParameter(
                    name="max_path_length",
                    type="integer",
                    description="Maximum path length to search (default: 3)",
                    required=False
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of paths to return (default: 10)",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        entity1 = kwargs.get("entity1")
        entity2 = kwargs.get("entity2")
        max_path_length = kwargs.get("max_path_length", 3)
        limit = kwargs.get("limit", 10)
        
        if not entity1 or not entity2:
            return FunctionResult(
                success=False,
                error="Missing required parameters: entity1 and entity2"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            # Build path finding query
            # This is a simplified path finding query - in production, you might want
            # a more sophisticated approach for large knowledge graphs
            path_query = f"""
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            
            SELECT ?path ?path_length WHERE {{
              {{
                # Direct connection
                SELECT (CONCAT(STR(?p1), " → ", STR(?o1)) as ?path) (1 as ?path_length) WHERE {{
                  <{entity1}> ?p1 ?o1 .
                  FILTER(?o1 = <{entity2}>)
                }}
                LIMIT {limit}
              }}
              UNION
              {{
                # Two-hop connection (if max_path_length >= 2)
                SELECT (CONCAT(STR(?p1), " → ", STR(?mid), " → ", STR(?p2)) as ?path) (2 as ?path_length) WHERE {{
                  <{entity1}> ?p1 ?mid .
                  ?mid ?p2 <{entity2}> .
                  FILTER(?mid != <{entity1}> && ?mid != <{entity2}>)
                }}
                LIMIT {limit}
              }}
            }}
            ORDER BY ?path_length
            LIMIT {limit}
            """
            
            # For longer paths, we'd need a more complex query
            # This is a simplified version for demonstration
            
            async with open_client(endpoint_url) as client:
                result = await client.execute_query(path_query)
                
                if result.success:
                    paths = []
                    for row in result.results:
                        path = row.get('path', '')
                        path_length = int(row.get('path_length', '0')) if row.get('path_length', '0').isdigit() else 0
                        
                        paths.append({
                            'path': path,
                            'length': path_length
                        })
                    
                    # Also check for direct properties
                    direct_query = f"""
                    SELECT ?property ?label WHERE {{
                      <{entity1}> ?property <{entity2}> .
                      OPTIONAL {{
                        ?property rdfs:label ?label .
                       
                      }}
                    }}
                    LIMIT 5
                    """
                    
                    direct_result = await client.execute_query(direct_query)
                    direct_connections = []
                    if direct_result.success and direct_result.results:
                        for d_row in direct_result.results:
                            direct_connections.append({
                                'property': d_row.get('property', ''),
                                'label': d_row.get('label', '')
                            })
                    
                    return FunctionResult(
                        success=True,
                        result={
                            'entity1': entity1,
                            'entity2': entity2,
                            'paths': paths,
                            'direct_connections': direct_connections,
                            'total_paths_found': len(paths)
                        }
                    )
                else:
                    return FunctionResult(
                        success=True,
                        result={
                            'entity1': entity1,
                            'entity2': entity2,
                            'paths': [],
                            'direct_connections': [],
                            'total_paths_found': 0,
                            'message': 'No paths found between entities'
                        }
                    )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Find relationship paths failed: {str(e)}"
            )


class ExplorePropertyValuesFunction(BaseFunction):
    """Explore values of a property across the knowledge graph."""

    builds_sparql = True
    
    def __init__(self):
        super().__init__(
            name="explore_property_values",
            description="The most frequent values of a property, with how many subjects use each (use it to learn the exact literal values, e.g. for FILTERs)"
        )
    
    def get_definition(self) -> FunctionDefinition:
        return FunctionDefinition(
            name=self.name,
            description=self.description,
            parameters=[
                FunctionParameter(
                    name="property",
                    type="string",
                    description="Property IRI",
                    required=True
                ),
                FunctionParameter(
                    name="limit",
                    type="integer",
                    description="Maximum number of examples to return (default: 10)",
                    required=False
                ),
                FunctionParameter(
                    name="value_type",
                    type="string",
                    description="Filter by value type: 'entity', 'literal', or 'any' (default: 'any')",
                    required=False
                )
            ]
        )
    
    async def execute(self, **kwargs) -> FunctionResult:
        kg = kwargs.get("kg")
        property_uri = kwargs.get("property")
        limit = kwargs.get("limit", 10)
        value_type = kwargs.get("value_type", "any")
        
        if not property_uri:
            return FunctionResult(
                success=False,
                error="Missing required parameter: property"
            )
        
        try:
            # Get endpoint URL from config
            endpoint_url = endpoint_for(kg)
            
            if not endpoint_url:
                return FunctionResult(
                    success=False,
                    error=f"Unknown knowledge graph: {kg}"
                )
            
            # Build query based on value type
            if value_type == "entity":
                value_filter = "FILTER(isIRI(?value))"
            elif value_type == "literal":
                value_filter = "FILTER(isLiteral(?value))"
            else:
                value_filter = ""
            
            query = f"""
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            
            SELECT ?value (COUNT(?subject) as ?usage_count) WHERE {{
              ?subject <{property_uri}> ?value .
              {value_filter}
            }}
            GROUP BY ?value
            ORDER BY DESC(?usage_count)
            LIMIT {limit}
            """
            
            # Also get statistics about the property
            stats_query = f"""
            SELECT 
              (COUNT(DISTINCT ?subject) as ?subject_count)
              (COUNT(DISTINCT ?value) as ?value_count)
              (COUNT(*) as ?total_uses)
            WHERE {{
              ?subject <{property_uri}> ?value .
            }}
            """
            
            async with open_client(endpoint_url) as client:
                # Get examples
                examples_result = await client.execute_query(query)
                
                # Get statistics
                stats_result = await client.execute_query(stats_query)
                
                examples = []
                if examples_result.success and examples_result.results:
                    for row in examples_result.results:
                        examples.append({
                            'value': row.get('value', ''),
                            'usage_count': int(row.get('usage_count', '1')) if row.get('usage_count', '1').isdigit() else 1
                        })
                
                stats = {}
                if stats_result.success and stats_result.results:
                    stats_row = stats_result.results[0]
                    stats = {
                        'subject_count': int(stats_row.get('subject_count', '0')) if stats_row.get('subject_count', '0').isdigit() else 0,
                        'value_count': int(stats_row.get('value_count', '0')) if stats_row.get('value_count', '0').isdigit() else 0,
                        'total_uses': int(stats_row.get('total_uses', '0')) if stats_row.get('total_uses', '0').isdigit() else 0
                    }
                
                return FunctionResult(
                    success=True,
                    result={
                        'property': property_uri,
                        'examples': examples,
                        'statistics': stats,
                        'value_type_filter': value_type
                    }
                )
                    
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Explore property values failed: {str(e)}"
            )
