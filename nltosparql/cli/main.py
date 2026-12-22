"""Command-line interface for NLtoSPARQL."""

import asyncio
import os
from typing import Optional
import click
from dotenv import load_dotenv

from ..llm.openai_client import OpenAIClient
from ..llm.ollama_client import OllamaClient
from ..sparql.qlever_client import QLeverClient
from ..settings import load_config


# Load environment variables
load_dotenv()


@click.group()
@click.version_option(package_name="nltosparql")
def cli():
    """NLtoSPARQL: Generate SPARQL queries from natural language using LLMs."""
    pass


def _load_config() -> dict:
    """Load the configuration (see nltosparql/settings.py)."""
    return load_config()


@cli.command()
@click.argument('question')
@click.option('--provider', '-p', default='ollama', 
              type=click.Choice(['ollama', 'openrouter']),
              help='LLM provider to use (ollama or openrouter)')
@click.option('--endpoint', '-e', default='wikidata',
              help='Endpoint to use (e.g., wikidata, dblp, dbpedia)')
@click.option('--model', '-m', default=None,
              help='Specific model to use (overrides config)')
@click.option('--verbose', '-v', is_flag=True,
              help='Enable verbose output')
@click.option('--ontology', '-o', 'ontologies', multiple=True,
              help='Path to ontology file(s) in Turtle format (relative to /ontologies)')
@click.option('--schema', 'schema_file', default=None, type=click.Path(exists=True, dir_okay=False),
              help='Text file with a schema description to use as context (e.g. from `nltosparql schema`)')
@click.option('--auto-schema', is_flag=True,
              help='Build a schema digest from the endpoint (and the --ontology files) instead of pasting the ontology files')
def query(question: str, provider: str, endpoint: str, model: Optional[str], verbose: bool, ontologies: tuple,
          schema_file: Optional[str], auto_schema: bool):
    """Generate a SPARQL query for a natural language question."""
    config = _load_config()
    
    # Get endpoint URL
    endpoints = config.get('endpoints', {})
    endpoint_url = endpoints.get(endpoint)
    if not endpoint_url:
        click.echo(f"Error: Unknown endpoint '{endpoint}'. Available: {', '.join(endpoints.keys())}", err=True)
        return
    
    # Get LLM configuration
    llm_config = config.get('llm', {}) or {}
    models_config = llm_config.get('models', {}) or {}
    
    if provider not in models_config:
        click.echo(f"Error: No configuration found for provider '{provider}'", err=True)
        return
    
    provider_config = models_config.get(provider, {}) or {}
    model_name = model or provider_config.get('model', '')
    temperature = provider_config.get('temperature', 0.1)
    max_tokens = provider_config.get('max_tokens', 4096)
    
    if verbose:
        click.echo(f"Using provider: {provider}")
        click.echo(f"Using model: {model_name}")
        click.echo(f"Using endpoint: {endpoint} ({endpoint_url})")
        click.echo(f"Question: {question}")
    
    # Initialize LLM client
    llm_client = None
    if provider == 'openrouter':
        # For OpenRouter (OpenAI-compatible API)
        api_key = os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            click.echo(f"Error: OPENROUTER_API_KEY environment variable not set", err=True)
            return
        
        # Get base URL from config if specified
        base_url = provider_config.get('base_url')
        
        llm_client = OpenAIClient(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=base_url
        )
    elif provider == 'ollama':
        llm_client = OllamaClient(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
    else:
        click.echo(f"Error: Provider '{provider}' not yet implemented", err=True)
        return
    
    # Initialize QLever client
    qlever_client = QLeverClient(endpoint_url)
    
    # Run the query generation
    asyncio.run(run_query_generation(
        question=question,
        llm_client=llm_client,
        qlever_client=qlever_client,
        verbose=verbose,
        provider=provider,
        endpoint=endpoint,
        ontologies=ontologies,
        model=model,
        schema_file=schema_file,
        auto_schema=auto_schema,
    ))


async def run_query_generation(question: str, llm_client, qlever_client, verbose: bool, provider: str, endpoint: str, ontologies: tuple = (),
                               model: Optional[str] = None, schema_file: Optional[str] = None, auto_schema: bool = False):
    """Run the query generation process using the agent."""
    click.echo("Generating SPARQL query using agent...")
    
    try:
        # Import here to avoid circular imports
        from nltosparql.utils.system_init import create_agent
        
        schema_text, prefixes = None, None
        if schema_file:
            with open(schema_file, encoding="utf-8") as f:
                schema_text = f.read()
        elif auto_schema:
            from nltosparql.schema import build_schema
            from nltosparql.settings import find_ontology
            digest = await build_schema(
                kg=endpoint, ontology_files=[str(find_ontology(o)) for o in ontologies],
                read_tbox_from_graph=True)
            schema_text, prefixes = digest.text, digest.prefixes
            if verbose:
                click.echo(f"Schema digest: {len(schema_text)} characters")

        # Create agent with knowledge graph name and ontologies
        agent = create_agent(
            provider=provider,
            model=model,
            verbose=verbose,
            kg_name=endpoint,
            ontologies=None if schema_text else (list(ontologies) if ontologies else None),
            schema_text=schema_text,
            prefixes=prefixes,
        )
        
        # Process question
        result = await agent.process_question(question, kg_name=endpoint)
        
        # Display results based on status
        if result['status'] == 'success':
            click.echo("\n" + "=" * 60)
            click.echo("SUCCESS: SPARQL query generated")
            click.echo("=" * 60)
            
            result_data = result['result']
            click.echo(f"\nKnowledge Graph: {result_data.get('knowledge_graph', 'N/A')}")
            click.echo(f"\nSPARQL Query:")
            click.echo("-" * 40)
            click.echo(result_data.get('sparql_query', 'N/A'))
            click.echo("-" * 40)
            
            if result_data.get('answer'):
                click.echo(f"\nAnswer: {result_data.get('answer')}")
            
            if result_data.get('explanation'):
                click.echo(f"\nExplanation: {result_data.get('explanation')}")
            
            # Show execution summary
            summary = agent.get_execution_summary()
            click.echo(f"\nExecution Summary:")
            click.echo(f"  Iterations: {summary['total_iterations']}")
            click.echo(f"  Function calls: {summary['total_function_calls']}")
            click.echo(f"  Successful: {summary['successful_function_calls']}")
            click.echo(f"  Failed: {summary['failed_function_calls']}")
            
            if verbose:
                click.echo(f"\nFunction call breakdown:")
                for func_name, count in summary['function_call_breakdown'].items():
                    click.echo(f"  {func_name}: {count}")
        
        elif result['status'] == 'cancelled':
            click.echo("\n" + "=" * 60)
            click.echo("CANCELLED: Could not generate satisfactory query")
            click.echo("=" * 60)
            
            result_data = result['result']
            click.echo(f"\nExplanation: {result_data.get('explanation', 'N/A')}")
            
            if result_data.get('best_attempt'):
                click.echo(f"\nBest attempt:")
                click.echo("-" * 40)
                click.echo(str(result_data.get('best_attempt')))
                click.echo("-" * 40)
        
        elif result['status'] == 'timeout':
            click.echo("\n" + "=" * 60)
            click.echo("TIMEOUT: Exceeded maximum iterations")
            click.echo("=" * 60)
            click.echo(f"\nError: {result.get('error', 'Unknown error')}")
            
            summary = agent.get_execution_summary()
            click.echo(f"\nProgress before timeout:")
            click.echo(f"  Iterations: {summary['total_iterations']}")
            click.echo(f"  Function calls: {summary['total_function_calls']}")
            
            # Show best attempt if available
            if result.get('best_attempt'):
                click.echo(f"\nBest attempt found:")
                click.echo("-" * 40)
                
                if result.get('best_sparql'):
                    click.echo(f"SPARQL Query:")
                    click.echo(result['best_sparql'])
                    click.echo()
                
                if result.get('best_answer'):
                    click.echo(f"Answer: {result['best_answer']}")
                    click.echo()
                
                # Show the full best attempt object if verbose
                if verbose:
                    click.echo(f"Full best attempt data:")
                    click.echo(str(result['best_attempt']))
                
                click.echo("-" * 40)
            else:
                click.echo(f"\nNo complete query or answer found in attempts.")
        
        elif result['status'] == 'error':
            click.echo("\n" + "=" * 60)
            click.echo("ERROR: Failed to generate query")
            click.echo("=" * 60)
            click.echo(f"\nError: {result.get('error', 'Unknown error')}")
        
        # Test the QLever connection if verbose
        if verbose:
            click.echo("\n" + "=" * 60)
            click.echo("Testing QLever connection...")
            connected = await qlever_client.test_connection()
            if connected:
                click.echo("Connected to QLever endpoint")
            else:
                click.echo("Failed to connect to QLever endpoint")
    
    except Exception as e:
        click.echo(f"\nError during query generation: {e}")
        if verbose:
            import traceback
            click.echo(f"\nTraceback:")
            click.echo(traceback.format_exc())


@cli.group()
def endpoints():
    """Manage QLever endpoints."""
    pass


@endpoints.command('list')
def endpoints_list():
    """List available QLever endpoints."""
    config = _load_config()
    endpoints = config.get('endpoints', {})
    
    click.echo("Available QLever endpoints:")
    for name, url in endpoints.items():
        click.echo(f"  {name}: {url}")


@endpoints.command('test')
@click.option('--endpoint', '-e', default='wikidata',
              help='Endpoint to test')
def endpoints_test(endpoint: str):
    """Test connection to a QLever endpoint."""
    config = _load_config()
    endpoints = config.get('endpoints', {}) or {}
    
    endpoint_url = endpoints.get(endpoint)
    if not endpoint_url:
        click.echo(f"Error: Unknown endpoint '{endpoint}'", err=True)
        return
    
    click.echo(f"Testing connection to {endpoint} ({endpoint_url})...")
    
    async def test():
        async with QLeverClient(endpoint_url) as client:
            connected = await client.test_connection()
            if connected:
                click.echo("Connection successful")
                # Get endpoint info
                info = await client.get_endpoint_info()
                if info:
                    triple_count = info.get('triple_count', 'unknown')
                    subject_count = info.get('subject_count', 'unknown')
                    predicate_count = info.get('predicate_count', 'unknown')
                    click.echo(f"  Triple count: {triple_count}")
                    click.echo(f"  Subject count: {subject_count}")
                    click.echo(f"  Predicate count: {predicate_count}")
                else:
                    click.echo("  Could not retrieve endpoint information")
            else:
                click.echo("Connection failed")
    
    asyncio.run(test())


@cli.command()
@click.option('--provider', '-p', default='ollama',
              type=click.Choice(['ollama', 'openrouter']),
              help='LLM provider to test (ollama or openrouter)')
def test(provider: str):
    """Test LLM provider connection."""
    config = _load_config()
    llm_config = config.get('llm', {})
    if not llm_config:
        llm_config = {}
    
    models_config = llm_config.get('models', {})
    if not models_config:
        models_config = {}
    
    if provider not in models_config:
        click.echo(f"Error: No configuration found for provider '{provider}'", err=True)
        return
    
    provider_config = models_config.get(provider, {})
    if not provider_config:
        provider_config = {}
    
    model_name = provider_config.get('model', '')
    
    click.echo(f"Testing {provider} connection with model '{model_name}'...")
    
    if provider == 'openrouter':
        api_key = os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            click.echo(f"Error: OPENROUTER_API_KEY environment variable not set", err=True)
            return
        
        async def test_openrouter():
            try:
                base_url = provider_config.get('base_url')
                client = OpenAIClient(
                    model=model_name,
                    api_key=api_key,
                    base_url=base_url if base_url else None
                )
                # Simple test message
                from ..llm.base import LLMMessage
                messages = [LLMMessage(role="user", content="Hello, are you working?")]
                response = await client.generate(messages)
                click.echo(f"✓ OpenRouter connection successful")
                click.echo(f"  Response: {response.content[:100]}...")
            except Exception as e:
                click.echo(f"✗ OpenRouter connection failed: {e}")
        
        asyncio.run(test_openrouter())
    
    elif provider == 'ollama':
        async def test_ollama():
            try:
                client = OllamaClient(model=model_name)
                from ..llm.base import LLMMessage
                messages = [LLMMessage(role="user", content="Hello, are you working?")]
                response = await client.generate(messages)
                click.echo(f"✓ Ollama connection successful")
                click.echo(f"  Response: {response.content[:100]}...")
            except Exception as e:
                click.echo(f"✗ Ollama connection failed: {e}")
        
        asyncio.run(test_ollama())
    
    else:
        click.echo(f"Error: Provider '{provider}' not yet implemented", err=True)


@cli.command()
@click.argument('query')
@click.option('--endpoint', '-e', default='wikidata',
              help='QLever endpoint to use for validation')
@click.option('--explain', is_flag=True,
              help='Use EXPLAIN to validate query')
@click.option('--format', 'format_query', is_flag=True,
              help='Format the query for better readability')
def validate(query: str, endpoint: str, explain: bool, format_query: bool):
    """Validate a SPARQL query."""
    config = _load_config()
    endpoints = config.get('endpoints', {}) or {}
    endpoint_url = endpoints.get(endpoint)
    
    if not endpoint_url:
        click.echo(f"Error: Unknown endpoint '{endpoint}'", err=True)
        return
    
    async def run_validation():
        from nltosparql.sparql.validator import QueryValidator
        from nltosparql.sparql.qlever_client import QLeverClient
        
        # Format query if requested
        if format_query:
            query_formatted = QueryValidator.format_query(query)
            click.echo("Formatted query:")
            click.echo("=" * 50)
            click.echo(query_formatted)
            click.echo("=" * 50)
        
        # First, do syntax validation
        click.echo("Performing syntax validation...")
        is_valid, errors = QueryValidator.validate_syntax(query)
        
        if not is_valid:
            click.echo("✗ Syntax validation failed:")
            for error in errors:
                click.echo(f"  - {error}")
            return
        
        click.echo("✓ Syntax validation passed")
        
        # Extract query information
        variables = QueryValidator.extract_variables(query)
        prefixes = QueryValidator.extract_prefixes(query)
        
        click.echo(f"\nQuery information:")
        click.echo(f"  Variables: {', '.join(variables) if variables else 'None'}")
        click.echo(f"  Prefixes: {len(prefixes)} found")
        for prefix, uri in prefixes.items():
            click.echo(f"    {prefix}: {uri}")
        
        # Validate with endpoint
        click.echo(f"\nValidating with endpoint {endpoint}...")
        async with QLeverClient(endpoint_url) as client:
            is_valid, error, result = await QueryValidator.validate_with_endpoint(
                client, query, explain
            )
            
            if is_valid:
                click.echo("Endpoint validation passed")
                if explain and result:
                    click.echo(f"\nEXPLAIN result: {result}")
            else:
                click.echo(f"Endpoint validation failed: {error}")
    
    asyncio.run(run_validation())


@cli.command()
@click.option('--endpoint', '-e', default='wikidata', help='Endpoint to describe')
@click.option('--ontology', '-o', 'ontologies', multiple=True,
              help='Ontology file(s) to read the declared schema from (default: read it from the endpoint)')
@click.option('--shapes', '-s', 'shapes', multiple=True, help='SHACL shapes file(s)')
@click.option('--no-introspect', is_flag=True,
              help='Do not profile the data (only the ontology and shapes files)')
@click.option('--check', is_flag=True,
              help='Print where the shapes or the ontology disagree with the data, not the digest')
@click.option('--out', 'out_file', default=None, help='Write the digest to this file instead of stdout')
def schema(endpoint: str, ontologies: tuple, shapes: tuple, no_introspect: bool, check: bool,
           out_file: Optional[str]):
    """Print a compact schema digest of an endpoint, for use with `query --schema`."""
    from nltosparql.schema import build_schema
    from nltosparql.settings import find_ontology

    digest = asyncio.run(build_schema(
        kg=endpoint, ontology_files=[str(find_ontology(o)) for o in ontologies],
        shapes_files=list(shapes), introspect=not no_introspect))
    text = ("\n".join(digest.issues) + "\n") if check else digest.text
    if out_file:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(text)
        click.echo(f"Wrote {len(text)} characters to {out_file}")
    else:
        click.echo(text, nl=False)
    for failure in digest.stats.get("failed", []):
        click.echo(f"warning: {failure}", err=True)


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()
