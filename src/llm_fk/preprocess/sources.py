"""Read-only CSV and SQL adapters; SQL drivers are imported only when needed."""
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from contextlib import contextmanager, ExitStack
from decimal import Decimal, InvalidOperation
from datetime import date, datetime, time
import pandas as pd
from ..types import TableId


@dataclass
class RawTable:
    identity: TableId
    frame: pd.DataFrame
    types: dict[str, str]

    def profile(self):
        from .statistics import profile
        if not hasattr(self, "_profile"):
            self._profile = profile(self)
        return self._profile

    def is_unique(self, names):
        from .database import UnsupportedOperation
        if not hasattr(self, "_comparison_columns"):
            self._comparison_columns = {}
        for name in names:
            if name not in self._comparison_columns:
                numeric = self.profile().column(name).type_family in {"integer", "numeric", "float"}
                values = [None if pd.isna(v) else Decimal(str(v)) if numeric else v for v in self.frame[name]]
                try:
                    set(values)
                except TypeError:
                    raise UnsupportedOperation("CSV values do not support exact equality") from None
                self._comparison_columns[name] = pd.Series(values, dtype=object)
        return not pd.DataFrame({n: self._comparison_columns[n] for n in names}).duplicated().any()

    def is_ind(self, name, other, target_name):
        from .statistics import comparison_values
        from .database import UnsupportedOperation
        if not isinstance(other, RawTable):
            raise ValueError("Use SPIDER or import for mixed CSV/database discovery")
        a = comparison_values(self.frame[name], self.profile().column(name).type_family in {"integer", "numeric", "float"})
        b = comparison_values(other.frame[target_name], other.profile().column(target_name).type_family in {"integer", "numeric", "float"})
        if a is None or b is None:
            raise UnsupportedOperation("CSV values cannot be compared reliably")
        return set(a) <= set(b)

    def pair_statistics(self, name, other, target_name, *, verified=False):
        from .statistics import pair_statistics
        from .database import CrossConnectionError
        if not isinstance(other, RawTable):
            raise CrossConnectionError("Cross-source pair statistics require an explicitly queryable connection")
        numeric = self.profile().column(name).type_family in {"integer", "numeric", "float"}
        numeric_b = other.profile().column(target_name).type_family in {"integer", "numeric", "float"}
        if numeric != numeric_b:
            return {"coverage": None, "out_of_range": None, "table_ratio": round(len(self.frame) / len(other.frame), 2) if len(other.frame) else None}
        return pair_statistics(self.frame[name], other.frame[target_name], len(self.frame), len(other.frame), verified=verified, numeric=numeric)


def csv_tables(config):
    directory = Path(config["path"])
    paths = sorted(directory.glob("*.csv"))
    selection = config.get("tables")
    if selection is not None:
        missing = set(selection) - {p.stem for p in paths}
        if missing:
            raise ValueError(f"CSV tables not found: {sorted(missing)}")
        paths = [p for p in paths if p.stem in selection]
    if not paths:
        raise ValueError(f"No CSV tables found in {directory}")
    for path in paths:
        encoding = config.get("encoding", "utf-8-sig")
        delimiter = config.get("delimiter", ",")
        with path.open(encoding=encoding, newline="") as stream:
            names = next(csv.reader(stream, delimiter=delimiter), [])
        if not names or any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError(f"Missing or duplicate CSV headers: {path.name}")
        # Read text first: preserve leading zeros and literal NA/N/A/NULL codes.
        # Only explicitly configured markers are missing (empty fields by default).
        # This must happen before both profiling and UCC/IND discovery.
        frame = pd.read_csv(path, encoding=encoding, sep=delimiter, dtype="string",
                            keep_default_na=False, na_values=config.get("null_values", [""]))
        types = dict(config.get("types", {}).get(path.stem, {}))
        unknown = set(types) - set(frame.columns)
        if unknown:
            raise ValueError(f"Type overrides refer to missing columns: {unknown}")
        from .rules import type_family
        for name, native in types.items():
            family = type_family(native)
            def convert(value):
                if pd.isna(value):
                    return None
                if family in {"integer", "numeric", "float"}:
                    number = Decimal(value)
                    if not number.is_finite() or (family == "integer" and number != number.to_integral_value()):
                        raise ValueError("Invalid finite numeric CSV value")
                    return int(number) if family == "integer" else number
                if family == "boolean":
                    if value.lower() not in {"0", "1", "false", "true"}:
                        raise ValueError("Invalid boolean CSV value")
                    return value.lower() in {"1", "true"}
                if family == "date": return date.fromisoformat(value)
                if family in {"datetime", "datetime_tz"}: return datetime.fromisoformat(value)
                if family == "time": return time.fromisoformat(value)
                return value
            # Object dtype prevents missing integer values from forcing float64.
            try:
                frame[name] = pd.Series([convert(v) for v in frame[name]], dtype=object)
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(f"CSV column {name!r} contains values incompatible with declared type {native!r}") from None
        yield RawTable(TableId(config["name"], config.get("database", ""),
                               config.get("schema", ""), path.stem), frame, types)


def sql_tables(config):
    """Streaming table handles; consume them before closing this generator."""
    from .database import SQLBackend
    backend = SQLBackend(config)
    try:
        yield from backend.tables()
    finally:
        backend.close()


@contextmanager
def open_sources(configs):
    """Keep database pools alive through preprocessing and release on every exit."""
    from .database import SQLBackend
    seen, result = set(), []
    with ExitStack() as stack:
        for config in configs:
            name = config.get("name")
            if not name or name in seen:
                raise ValueError("Each source needs a unique nonempty name")
            seen.add(name)
            kind = config.get("kind", "csv")
            if kind == "csv":
                result.extend(csv_tables(config))
            elif kind in {"mysql", "postgres", "sqlserver"}:
                backend = SQLBackend(config)
                stack.callback(backend.close)
                result.extend(backend.tables())
            else:
                raise ValueError(f"Unsupported data source: {kind}")
        yield result


def read_sources(configs):
    seen = set()
    for config in configs:
        name = config.get("name")
        if not name or name in seen:
            raise ValueError("Each source needs a unique nonempty name")
        seen.add(name)
        kind = config.get("kind", "csv")
        if kind == "csv":
            yield from csv_tables(config)
        elif kind in {"mysql", "postgres", "sqlserver"}:
            yield from sql_tables(config)
        else:
            raise ValueError(f"Unsupported data source: {kind}")
