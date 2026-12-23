"""Regex-based {{variable}} prompt template extractor and renderer without eval or Jinja (used on hot path)."""

import re
from typing import Any

# Match {{variable_name}} placeholders safely without supporting arbitrary expressions.
PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")


class MissingPromptVariableError(ValueError):
    """Raised when a required {{variable}} in a prompt template is missing from inputs."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(f"Missing prompt variable(s): {', '.join(missing)}")


def extract_variables(template: str) -> list[str]:
    """Return unique {{variable}} placeholder names appearing in template in first-seen order."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for match in PLACEHOLDER_RE.finditer(template):
        name = match.group(1)
        if name not in seen_set:
            seen_set.add(name)
            seen.append(name)
    return seen


def render_template(
    template: str,
    variables: dict[str, Any] | None = None,
    *,
    declared_variables: list[str] | None = None,
) -> str:
    """Render {{variable}} placeholders in a single regex pass; raise MissingPromptVariableError if missing."""
    vars_map = variables if isinstance(variables, dict) else {}

    required: list[str] = extract_variables(template)
    required_set = set(required)
    for var_name in declared_variables or []:
        if var_name and var_name not in required_set:
            required.append(var_name)
            required_set.add(var_name)

    missing = [name for name in required if name not in vars_map or vars_map[name] is None]
    if missing:
        raise MissingPromptVariableError(missing)

    return PLACEHOLDER_RE.sub(lambda match: str(vars_map[match.group(1)]), template)
