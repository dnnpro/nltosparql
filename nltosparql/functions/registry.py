"""Function registry for managing available functions."""

from typing import Dict, List, Optional, Any
from .base import BaseFunction, FunctionResult
from ..sparql.backend import SparqlBackend, using_backend
from ..sparql.text import expand_iri, literal_body, looks_like_iri

# Arguments of the built-in functions that are pasted into SPARQL as <IRI> or as the body
# of a string literal.
IRI_ARGS = ("entity", "entity1", "entity2", "property_uri", "subject", "property")
TEXT_ARGS = ("query", "concept")
# Integer arguments pasted into SPARQL, with their allowed range.
INT_ARGS = {"limit": (1, 100), "limit_per_property": (1, 50), "max_path_length": (1, 3)}


class FunctionRegistry:
    """Registry for managing functions that can be called by the LLM."""
    
    def __init__(
        self,
        kg_name: str = "wikidata",
        backend: Optional[SparqlBackend] = None,
        prefixes: Optional[Dict[str, str]] = None,
    ):
        """`backend`, when given, runs the functions' SPARQL instead of the endpoint
        configured for `kg_name` (see sparql/backend.py). `prefixes` lets IRI arguments
        be given as prefixed names (`ex:name`)."""
        self._functions: Dict[str, BaseFunction] = {}
        self.kg_name = kg_name
        self.backend = backend
        self.prefixes: Dict[str, str] = dict(prefixes or {})
    
    def register(self, function: BaseFunction) -> None:
        """
        Register a function in the registry.
        
        Args:
            function: Function to register
        """
        self._functions[function.name] = function
    
    def unregister(self, function_name: str) -> None:
        """
        Unregister a function from the registry.
        
        Args:
            function_name: Name of the function to unregister
        """
        if function_name in self._functions:
            del self._functions[function_name]
    
    def get_function(self, function_name: str) -> Optional[BaseFunction]:
        """
        Get a function by name.
        
        Args:
            function_name: Name of the function to get
            
        Returns:
            Function object or None if not found
        """
        return self._functions.get(function_name)
    
    def list_functions(self) -> List[str]:
        """
        List all registered function names.
        
        Returns:
            List of function names
        """
        return list(self._functions.keys())
    
    def get_function_definitions(self) -> List[Dict[str, Any]]:
        """
        Get function definitions in LLM format.
        
        Returns:
            List of function definitions as dictionaries
        """
        definitions = []
        for function in self._functions.values():
            definitions.append(function.get_definition().to_dict())
        return definitions
    
    async def execute_function(self, function_name: str, arguments: Dict[str, Any]) -> FunctionResult:
        """
        Execute a function with the given arguments.
        
        Args:
            function_name: Name of the function to execute
            arguments: Arguments to pass to the function
            
        Returns:
            FunctionResult object
        """
        function = self.get_function(function_name)
        if not function:
            return FunctionResult(
                success=False,
                error=f"Function '{function_name}' not found"
            )
        
        # Validate arguments (ignoring kg - it's set by the registry)
        # Remove kg from arguments for validation since it's auto-set by registry
        validation_args = {k: v for k, v in arguments.items() if k != "kg"}
        validation_errors = function.validate_arguments(validation_args)
        if validation_errors:
            return FunctionResult(
                success=False,
                error=f"Argument validation failed: {', '.join(validation_errors)}"
            )
        
        if function.builds_sparql:
            try:
                arguments = self.prepare_arguments(arguments)
            except ValueError as e:
                return FunctionResult(success=False, error=str(e))

        try:
            # Execute the function with kg_name from registry
            with using_backend(self.backend):
                return await function.execute(**arguments, kg=self.kg_name)
        except Exception as e:
            return FunctionResult(
                success=False,
                error=f"Function execution failed: {str(e)}"
            )
    
    def prepare_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Check IRI arguments (expanding known prefixed names) and escape search text, so
        model-written arguments cannot break or change the functions' SPARQL."""
        out = dict(arguments)
        for key in IRI_ARGS:
            if out.get(key):
                out[key] = expand_iri(out[key], self.prefixes)
        for key in TEXT_ARGS:
            if isinstance(out.get(key), str):
                out[key] = literal_body(out[key])
        for key, (low, high) in INT_ARGS.items():
            if out.get(key) is not None:
                try:
                    out[key] = max(low, min(high, int(out[key])))
                except (TypeError, ValueError):
                    raise ValueError(f"{key} must be an integer") from None
        obj = out.get("object")
        if isinstance(obj, str) and obj:
            out["object"] = (expand_iri(obj, self.prefixes) if looks_like_iri(obj, self.prefixes)
                             else literal_body(obj))
        return out

    def clear(self) -> None:
        """Clear all registered functions."""
        self._functions.clear()
