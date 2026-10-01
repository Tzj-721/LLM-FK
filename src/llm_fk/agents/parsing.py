"""Parse only explicit decisions, then validate membership in the given choices."""
import json
import re


class DecisionError(ValueError):
    pass


class MissingDecision(DecisionError):
    pass


def field(text, name, *, normalize=lambda value: value):
    decoder = json.JSONDecoder()
    values = []
    for i, char in enumerate(text):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and name in obj:
                values.append(normalize(obj[name]))
    if not values:
        raise MissingDecision(f"Missing explicit JSON field {name!r}")
    if any(v != values[0] for v in values):
        raise DecisionError("Contradictory decisions in response")
    return values[0]


def normalize_empty_key(value):
    """Normalize only explicit empty decisions, never false, zero or arbitrary text."""
    if value is None or value == []:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "null"}:
        return None
    return value


def key_field(text):
    """Accept empty/NULL responses and explicit pk fields for both Profiler paths."""
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", stripped, re.I | re.S)
    if fenced:
        stripped = fenced.group(1).strip()
    if not stripped or stripped.lower() == "null":
        return None
    try:
        literal = json.loads(stripped)
    except json.JSONDecodeError:
        pass
    else:
        if normalize_empty_key(literal) is None:
            return None
    # Accept uppercase NULL as a model response even though it is not standard JSON.
    normalized = re.sub(r'("pk"\s*:\s*)null(?=\s*[,}])', r'\1null', stripped, flags=re.I)
    return field(normalized, "pk", normalize=normalize_empty_key)


def select_key(text, count):
    value = key_field(text)
    if value is None:
        return None
    if isinstance(value, bool) or not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise DecisionError("pk must be a candidate index or null")
    index = int(value)
    if not 1 <= index <= count:
        raise DecisionError("pk is outside the candidate list")
    return index - 1


def infer_key(text, columns):
    value = key_field(text)
    if value is None:
        return []
    if not isinstance(value, list) or not value or any(not isinstance(c, str) for c in value):
        raise DecisionError("schema pk must be a nonempty column-name array or null")
    if len(set(value)) != len(value) or not set(value) <= set(columns):
        raise DecisionError("schema pk must contain distinct, existing column names")
    return value


def binary(text):
    try:
        value = field(text, "result")
    except MissingDecision:
        stripped = text.strip()
        matches = re.findall(r"^(?:Decision|结论)\s*[:：]\s*(True|False|Yes|No|是|否)\s*$", stripped, re.I | re.M)
        if len(matches) != 1:
            raise
        value = matches[0]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.strip().lower() in {"yes", "true", "是"}:
            return True
        if value.strip().lower() in {"no", "false", "否"}:
            return False
    raise DecisionError("result must be an explicit Yes/No decision")


def choose(text, key, choices):
    value = field(text, key)
    if not isinstance(value, str) or value.strip() not in choices:
        raise DecisionError(f"{key} must exactly identify one offered option")
    return choices[value.strip()]


def domain(text):
    if not text.strip():
        raise DecisionError("Interpreter returned empty domain knowledge")
    return text.strip()
