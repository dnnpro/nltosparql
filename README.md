# NLtoSPARQL: Natural Language to SPARQL Query Generation

A proof-of-concept system for generating SPARQL queries from natural language input using Large Language Models (LLMs) with function-calling capabilities. Supports both cloud LLM APIs (via OpenRouter) and local models (via Ollama).

## Features

- **Function-Calling LLMs**: Implements GRASP-inspired approach with functions for exploring knowledge graphs
- **Multi-LLM Support**: Switch between models served locally by Ollama or in the cloud via OpenRouter
- **Endpoints Integration**: Works with any SPARQL endpoint (including an experimental client for the QLever engine)
- **Ontology Support**: Use custom ontologies to guide query generation
- **CLI Interface**: User interaction happens via cli, --verbose strongly suggested

## Architecture

The system follows a modular architecture:

```
nltosparql/
├── llm/              # LLM provider implementations
├── functions/        # Function-calling system
├── sparql/          # SPARQL execution and validation
├── agent/           # Reasoning agent and instructions
└── cli/             # Command-line interface
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd nltosparql
```

2. Install dependencies:
```bash
pip install -e .
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

## Configuration

Edit `nltosparql/default.yaml`, point `NLTOSPARQL_CONFIG` to your own copy, or set environment variables:

- `OLLAMA_HOST`: Ollama server URL (default: http://localhost:11434)
- `QLEVER_ENDPOINT`: Default QLever endpoint

For usage with ollama it is strongly recommended to set OLLAMA_CONTEXT_LENGTH to a minimum of 16k in the environment where ollama is deployed.

## Usage

### Basic Usage

```bash
# Generate SPARQL query for a natural language question
nltosparql query --provider ollama --endpoint wikidata --verbose "Who was the Governor of Ohio by the end of 2011?"
```

### Using Ontologies

You can provide custom ontologies to guide the LLM in generating SPARQL queries. Ontologies help the model understand the schema, class hierarchies, and relationships in your knowledge graph.

Place your ontology files (in Turtle format) in the `ontologies/` directory:

```bash
ontologies/
├── my_ontology.ttl
└── another_ontology.ttl
```

Then use the `-o` or `--ontology` option:

```bash
# Single ontology
nltosparql query --provider ollama --endpoint wikidata --verbose "Your question" --ontology my_ontology.ttl

# Multiple ontologies
nltosparql query --provider ollama --endpoint wikidata --verbose "Your question" \
  --ontology ontology_1.ttl \
  --ontology ontology_2.ttl
```

### Available Commands

```bash
# Show help
nltosparql --help

# List available QLever endpoints
nltosparql endpoints list

# Test connection to an endpoint
nltosparql endpoints test --endpoint wikidata

# Interactive mode (experimental, do not use)
nltosparql interactive
```

## Library Use

Other applications can call the agent directly and route its SPARQL through their own backend:

```python
from nltosparql.api import generate_query

result = await generate_query(
    "Which paintings were made after 1990?",
    llm=llm_client,              # any nltosparql.llm.base.BaseLLM
    backend=my_backend,          # optional: any object with async execute_query(query, limit, timeout) -> SPARQLResult
    ontology_text=schema_text,   # optional schema context
    instructions="...",          # optional extra prompt section (query dialect, conventions)
    extra_functions=[...],       # optional extra tools (BaseFunction)
)
result["status"], result["result"]["sparql_query"]
```

Without `backend`, `kg` must name an endpoint in the configuration.

## Function-Calling System

The system provides the following functions for LLMs to explore knowledge graphs:

1. **search_entity(kg, query)**: Search for entities in the knowledge graph
2. **search_property(kg, query)**: Search for properties
3. **list_triples(kg, subj, prop, obj)**: List triples with constraints
4. **execute_query(kg, sparql)**: Execute SPARQL query and return results
5. **validate_query(kg, sparql)**: Validate SPARQL query
6. **answer(kg, sparql, answer)**: Provide final answer

## Development

### Setting up Development Environment

```bash
pip install -e ".[dev]"
pre-commit install
```

### Running Tests

```bash
pytest tests/
```

### Code Style

```bash
black nltosparql/
isort nltosparql/
mypy nltosparql/
```

## Project Structure

- `nltosparql/llm/`: LLM provider implementations (OpenAI-like, Ollama)
- `nltosparql/functions/`: Function definitions and registry
- `nltosparql/sparql/`: QLever client and query validation
- `nltosparql/agent/`: Reasoning agent pattern
- `nltosparql/cli/`: Command-line interface
- `nltosparql/default.yaml`: default configuration
- `nltosparql/api.py`: library entry point

## License

This is an educational project.

## Acknowledgments

- Inspired by GRASP: Generic Reasoning And SPARQL Generation across Knowledge Graphs
- Uses QLever SPARQL endpoints from University of Freiburg
- Built with Python and modern LLM libraries
