"""Compute statistics from full columns; prompt samples never replace the data."""
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import math
import re
import json
import pandas as pd
from ..types import ColumnProfile, TableProfile
from .rules import base_type, type_family

EXCLUDED_TYPES = {"float", "double", "real", "bool", "boolean", "bit", "decimal"}


def scalar(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.hex()
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def normalized_type(native, series):
    if native:
        name = native.lower().split("(")[0].strip()
        if name in {"int", "integer", "smallint", "bigint", "tinyint", "mediumint", "serial", "bigserial"}:
            return "integer"
        if name in {"decimal", "numeric", "number", "money", "smallmoney"}:
            return "decimal"
        if name in {"float", "double", "double precision", "real"}:
            return "float"
        if name in {"bool", "boolean", "bit"}:
            return "boolean"
        if name in {"varchar", "nvarchar", "char", "nchar", "text", "ntext", "string", "uuid", "uniqueidentifier", "character varying", "character"}:
            return "string"
        if name in {"date", "datetime", "datetime2", "timestamp", "timestamp without time zone", "timestamp with time zone", "time"}:
            return "datetime"
        if name in {"binary", "varbinary", "blob", "bytea", "image"}:
            return "binary"
        return "other"
    values = series.dropna().astype(str)
    if values.empty:
        return "string"
    if values.str.lower().isin(["true", "false"]).all():
        return "boolean"
    if values.str.fullmatch(r"-?(?:0|[1-9][0-9]*)").all():
        return "integer"
    # Numeric-looking codes such as 001 remain strings.
    if values.str.fullmatch(r"[+-]?(?:[0-9]+\.[0-9]*|[0-9]*\.[0-9]+)(?:[eE][+-]?[0-9]+)?").all():
        return "decimal"
    if values.str.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]*)?[eE][+-]?[0-9]+").all():
        return "float"
    return "string"


def numeric_values(series):
    values = []
    try:
        for value in series.dropna():
            number = Decimal(str(value))
            if not number.is_finite():
                return None
            values.append(number)
    except (InvalidOperation, ValueError):
        return None
    return values


def profile(raw):
    columns = []
    for position, name in enumerate(raw.frame.columns):
        series = raw.frame[name]
        nonnull = series.dropna()
        dtype = normalized_type(raw.types.get(name), series)
        minimum = maximum = None
        if not nonnull.empty:
            values = numeric_values(series) if dtype in {"integer", "decimal", "float"} else None
            if values is not None:
                minimum, maximum = scalar(min(values)), scalar(max(values))
            elif dtype in {"string", "datetime"}:
                minimum, maximum = min(map(str, nonnull)), max(map(str, nonnull))
        native = raw.types.get(name, dtype)
        numeric = numeric_values(series) if dtype in {"integer", "decimal", "float"} else None
        cardinality = len(set(numeric)) if numeric is not None else int(nonnull.map(scalar).nunique())
        columns.append(ColumnProfile(name, position, base_type(native), native,
                                     cardinality, int(series.isna().sum()),
                                     round(float(nonnull.astype(str).str.len().mean()), 4) if len(nonnull) else None,
                                     minimum, maximum, type_family(native), len(nonnull),
                                     {"equality": True, "distinct": True, "ordering": minimum is not None, "metanome": True}))
    sample = [[scalar(v) for v in row] for row in raw.frame.head(5).itertuples(index=False, name=None)]
    return TableProfile(raw.identity, len(raw.frame), columns, sample)


def pair_statistics(source, target, rows_a, rows_b, *, verified=False, numeric=None):
    a, b = comparison_values(source, numeric), comparison_values(target, numeric)
    coverage = outside = None
    if a and b:
        ua, ub = set(a), set(b)
        coverage = round((len(ua) if verified else len(ua & ub)) / len(ub), 2)
        try:
            low, high = min(a), max(a)
            outside = round(sum(v < low or v > high for v in ub) / len(ub), 2)
        except TypeError:
            pass
    return {"coverage": coverage, "out_of_range": outside,
            "table_ratio": round(rows_a / rows_b, 2) if rows_b else None}


def comparison_values(series, numeric=None):
    """Use exact decimals for numeric CSV data, preserving string identifiers."""
    if numeric is None:
        numeric = normalized_type(None, series) in {"integer", "decimal", "float"}
    if numeric:
        return numeric_values(series)
    values = list(series.dropna())
    try:
        set(values)
    except TypeError:
        return None
    if any(isinstance(v, float) and not math.isfinite(v) for v in values):
        return None
    return values


def cross_statistics(source, name, target, target_name, *, verified=False):
    """Move two typed bounds, never complete columns, between connections."""
    from .database import SQLTable
    from datetime import time
    a, b = source.profile(), target.profile()
    ca, cb = a.column(name), b.column(target_name)
    result = {"coverage": None, "out_of_range": None,
              "table_ratio": round(a.rows / b.rows, 2) if b.rows else None}
    if not ca.non_null_count or not cb.cardinality:
        return result
    if verified and ca.cardinality is not None:
        result["coverage"] = round(ca.cardinality / cb.cardinality, 2)
    if ca.minimum is None or ca.maximum is None:
        return result
    # String collations and unknown native ordering need explicit common semantics.
    if ca.type_family != cb.type_family or ca.type_family not in {"integer", "numeric", "date", "datetime", "time"}:
        return result
    convert = {"integer": Decimal, "numeric": Decimal, "date": date.fromisoformat,
               "datetime": datetime.fromisoformat, "time": time.fromisoformat}[ca.type_family]
    try:
        low, high = convert(str(ca.minimum)), convert(str(ca.maximum))
    except (ValueError, InvalidOperation):
        return result
    if isinstance(target, SQLTable):
        from sqlalchemy import select, func, or_
        col = target.table.c[target_name]
        count = target.optional_pair_statistic(source, name, target, target_name, "out_of_range",
            select(func.count(col.distinct())).where(or_(col < low, col > high)),
            mode="converted_bounds:" + ca.type_family)
        if count is not None:
            result["out_of_range"] = round(count / cb.cardinality, 2)
    else:
        try:
            values = {convert(str(v)) for v in target.frame[target_name].dropna()}
            count = sum(v < low or v > high for v in values)
            result["out_of_range"] = round(count / cb.cardinality, 2)
        except (ValueError, InvalidOperation, TypeError):
            pass
    return result
