"""Configuration and ontology file lookup.

The configuration is `default.yaml` inside the package, or the file named by the
`NLTOSPARQL_CONFIG` environment variable. Ontology paths are taken as given (absolute or
relative to the working directory) and otherwise looked up in the `ontologies/` folder of
the working directory or of a source checkout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR / "default.yaml"


def config_path() -> Path:
    """The configuration file in use."""
    return Path(os.environ.get("NLTOSPARQL_CONFIG") or DEFAULT_CONFIG)


def load_config() -> Dict[str, Any]:
    """Load the configuration, or an empty one if the file is missing."""
    try:
        with open(config_path(), encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


def ontology_dirs() -> List[Path]:
    """Folders searched for ontology files given by a bare name."""
    return [Path.cwd() / "ontologies", PACKAGE_DIR.parent / "ontologies"]


def find_ontology(path: str) -> Path:
    """Resolve an ontology path; raise FileNotFoundError if it is nowhere."""
    candidates = [Path(path)] + [d / path for d in ontology_dirs()]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Ontology file not found: {path}")


def list_ontologies() -> List[str]:
    """Names of the .ttl files in the ontology folders."""
    names = set()
    for d in ontology_dirs():
        if d.is_dir():
            names.update(p.name for p in d.glob("*.ttl"))
    return sorted(names)
