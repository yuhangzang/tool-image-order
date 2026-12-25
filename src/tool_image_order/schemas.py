"""Versioned JSON Schema loading and referential-integrity validation."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

import jsonschema


@lru_cache(maxsize=8)
def load_schema(name: str) -> dict[str, Any]:
    """Load a bundled JSON schema by basename (e.g., 'case', 'run', 'result', 'trace')."""
    filename = f"{name}.schema.json" if not name.endswith(".json") else name
    schema_ref = resources.files("tool_image_order").joinpath("schemas", filename)
    return json.loads(schema_ref.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def load_validator(name: str) -> jsonschema.Draft202012Validator:
    """Return a cached compiled Draft 2020-12 validator for the named schema."""
    schema = load_schema(name)
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def validate_record(schema_name: str, instance: dict[str, Any]) -> None:
    """Validate a single record against its versioned JSON schema."""
    load_validator(schema_name).validate(instance)


def validate_run_bundle(
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    valid_case_ids: set[str] | None = None,
) -> None:
    """Validate manifest + results rows, rejecting duplicates, missing fields, and orphan FKs."""
    validate_record("run", manifest)
    run_id = manifest["run_id"]
    seen_case_ids: set[str] = set()
    for idx, row in enumerate(results):
        validate_record("result", row)
        if row["run_id"] != run_id:
            raise ValueError(
                f"Result row {idx} has orphan run_id={row['run_id']!r} != manifest run_id={run_id!r}"
            )
        cid = row["case_id"]
        if cid in seen_case_ids:
            raise ValueError(f"Duplicate case_id in results: {cid!r}")
        seen_case_ids.add(cid)
        if valid_case_ids is not None and cid not in valid_case_ids:
            raise ValueError(f"Result row {idx} references unknown case_id={cid!r}")
