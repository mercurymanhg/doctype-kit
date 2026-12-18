"""Validate extracted data against a doc type's JSON Schema.

ponytail: a subset of JSON Schema - type, properties, required, items, enum, pattern,
minimum, maximum, minLength, maxLength, minItems, additionalProperties: false, and
format: date. That covers flat and nested extraction schemas. If a doc type needs $ref,
oneOf or conditionals, swap this function for the `jsonschema` package.
"""
from __future__ import annotations

import datetime
import math
import re

from .core import Issue

TYPES = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool))
               or (isinstance(v, float) and v.is_integer()),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


def validate(value, schema: dict, path: str = "") -> list:
    issues: list = []
    here = path or "$"
    types = schema.get("type")
    if types:
        types = [types] if isinstance(types, str) else types
        if not any(TYPES.get(t, lambda v: True)(value) for t in types):
            return [Issue(here, f"expected {' or '.join(types)}, got {type(value).__name__}")]
    if isinstance(value, float) and not math.isfinite(value):
        return [Issue(here, "not a finite number")]
    if "enum" in schema and not any(
            item == value and isinstance(item, bool) == isinstance(value, bool) for item in schema["enum"]):
        issues.append(Issue(here, f"must be one of {schema['enum']}"))
    if value is None:
        return issues

    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            issues.append(Issue(here, f"shorter than {schema['minLength']} characters"))
        if len(value) > schema.get("maxLength", len(value)):
            issues.append(Issue(here, f"longer than {schema['maxLength']} characters"))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            issues.append(Issue(here, f"does not match {schema['pattern']}"))
        if schema.get("format") == "date":
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError
                datetime.date.fromisoformat(value)
            except ValueError:
                issues.append(Issue(here, "not an ISO date (YYYY-MM-DD)"))
    elif TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            issues.append(Issue(here, f"below minimum {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            issues.append(Issue(here, f"above maximum {schema['maximum']}"))
    elif isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                issues.append(Issue(f"{path}.{name}".lstrip("."), "required field is missing"))
        for name, item in value.items():
            child = f"{path}.{name}".lstrip(".")
            if name in props:
                issues.extend(validate(item, props[name], child))
            elif schema.get("additionalProperties") is False:
                issues.append(Issue(child, "field is not in the schema"))
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            issues.append(Issue(here, f"fewer than {schema['minItems']} items"))
        if "items" in schema:
            for i, item in enumerate(value):
                issues.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return issues
