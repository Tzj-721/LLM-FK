"""Server-side aggregates and dependency checks; no full-table Python reads."""
import os
import re
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from time import monotonic
from ..types import TableId, TableProfile, ColumnProfile
from .rules import base_type, type_family
from .statistics import scalar
from .timeouts import seconds
from .primary_keys import read_primary_key


class UnsupportedOperation(ValueError):
    """A positively identified type/operator limitation, not a general SQL failure."""


class DatabaseQueryError(RuntimeError):
    """Safe query diagnostics without driver messages, SQL, or bound values."""

    def __init__(self, dialect, original):
        args = getattr(original, "args", ())
        code = args[0] if args and type(args[0]) is int else None
        state = getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)
        # ODBC drivers expose SQLSTATE and the server code through exception args.
        if state is None and args and isinstance(args[0], str) and re.fullmatch(r"[A-Z0-9]{5}", args[0]):
            state = args[0]
        if code is None and dialect == "mssql" and len(args) > 1:
            match = re.search(r"\((\d+)\)(?:\s*\([A-Za-z][A-Za-z0-9_]*\))?\s*$", str(args[1]))
            if match:
                code = int(match.group(1))
        self.details = {"dialect": dialect, "code": code}
        if isinstance(state, str) and re.fullmatch(r"[A-Z0-9]{5}", state):
            self.details["sqlstate"] = state
        # Compare original errors in memory without persisting messages or data values.
        self.signature = (dialect, type(original).__name__, code, self.details.get("sqlstate"),
                          hashlib.sha256(str(original).encode("utf-8", errors="replace")).digest())
        # Infrastructure, authorization, cancellation, and malformed-query failures
        # must never teach the optional-statistics cache that a type is unsupported.
        fatal_codes = {
            "mysql": {1040, 1044, 1045, 1049, 1053, 1054, 1064, 1142, 1143, 1146,
                      1205, 1213, 1227, 1317, 2002, 2003, 2006, 2013, 3024},
            "mssql": {102, 156, 207, 208, 229, 230, 262, 916, 1205, 1222, 18456, 4060},
        }
        self.fatal = (code in fatal_codes.get(dialect, set())
                      or self.details.get("sqlstate", "")[:2] in {"08", "28", "40", "53", "54", "57", "58"}
                      or self.details.get("sqlstate") in {"42501", "42601", "42703", "42P01", "42S02", "42S22", "HYT00", "HYT01"}
                      or isinstance(original, (ConnectionError, TimeoutError))
                      or type(original).__name__ == "InterfaceError"
                      or (code is None and "sqlstate" not in self.details))
        super().__init__("Database query failed; see safe database_error diagnostics")

    def at(self, table, operation, column=None):
        self.details.update(table=table, operation=operation)
        if column is not None:
            self.details["column"] = column
        return self


class CrossConnectionError(ValueError):
    """An operation would require moving full values between independent sources."""


def optional_query(query, statement):
    """Return a value or safe failure metadata after three identical failures."""
    signatures = []
    for attempt in range(3):
        try:
            return query(statement)[0][0], None
        except (UnsupportedOperation, DatabaseQueryError) as exc:
            if isinstance(exc, DatabaseQueryError) and exc.fatal:
                raise
            signature = getattr(exc, "signature", None)
            if signature is None:
                signature = (type(exc).__name__, hashlib.sha256(str(exc).encode("utf-8")).digest())
            signatures.append(signature)
            if attempt == 2:
                if len(set(signatures)) != 1:
                    raise
                return None, {"attempts": 3, "error": dict(getattr(exc, "details", {})),
                              "error_type": type(exc).__name__}


def unsupported_type_error(exc):
    original = getattr(exc, "orig", exc)
    code = getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)
    message = str(original).lower()
    # Undefined function alone also covers programming errors: require a type/operator diagnosis.
    if code in {"42883", "42804"} and any(s in message for s in (
            "could not identify an equality operator", "could not identify an ordering operator",
            "function min(", "function max(", "operator does not exist:")):
        return True
    return any(s in message for s in (
        "data type text cannot be used as an operand to the union",
        "data type ntext cannot be used as an operand to the union",
        "cannot be compared or sorted, except when using is null",
        "invalid for min operator", "invalid for max operator", "invalid for count operator",
        "is not comparable. it cannot be used in the distinct clause",
        "operand type clash: geometry", "operand type clash: geography"))


@dataclass
class SQLTable:
    identity: TableId
    backend: object
    table: object
    source_config: dict
    types: dict
    ordinal: dict
    primary_key: list
    profile_cache: TableProfile | None = None
    bounds: dict | None = None

    def query(self, statement):
        return self.backend.query(statement)

    def _statistic_cache(self):
        # Backend instances live for one source in one preprocessing run. Keep full
        # native types (including precision/length) and database identities separate.
        if not hasattr(self.backend, "statistic_failures"):
            self.backend.statistic_failures = {}
        return self.backend.statistic_failures

    def _statistic_key(self, name, kind):
        return self.identity.database, self.types[name].strip(), kind

    def _cached_statistic(self, name, kind):
        record = self._statistic_cache().get(self._statistic_key(name, kind))
        if record is None:
            return False
        self._statistics_unavailable.setdefault(name, {})[kind] = {**record, "cached": True}
        return True

    def _optional_statistic(self, name, kind, statement):
        try:
            value, record = optional_query(self.query, statement)
        except DatabaseQueryError as exc:
            raise exc.at(self.identity.table, kind, name) from None
        if record is not None:
            self._statistic_cache()[self._statistic_key(name, kind)] = record
            self._statistics_unavailable.setdefault(name, {})[kind] = {**record, "cached": False}
        return value

    def optional_pair_statistic(self, source, name, target, target_name, operation, statement, *, mode):
        """Cache unavailable pair queries on the executing backend, independently of profiles."""
        from ..types import ColumnId, ForeignKey
        def endpoint(raw, column):
            profile = raw.profile().column(column)
            sql_column = raw.table.c[column] if isinstance(raw, SQLTable) else None
            collation = getattr(sql_column.type, "collation", None) if sql_column is not None else None
            return (raw.identity.source, raw.identity.database, raw.identity.schema,
                    id(getattr(raw, "backend", None)), profile.native_type.strip(), collation)
        # Preserve source/target order, full types, connection identities, collations,
        # and query mode. Bound-literal comparisons are distinct from column joins.
        key = (endpoint(source, name), endpoint(target, target_name), operation, mode)
        if not hasattr(self.backend, "pair_statistic_failures"):
            self.backend.pair_statistic_failures = {}
        cache = self.backend.pair_statistic_failures
        record = cache.get(key)
        cached = record is not None
        pair = ForeignKey(ColumnId(source.identity, name), ColumnId(target.identity, target_name))
        if not cached:
            try:
                value, record = optional_query(self.query, statement)
            except DatabaseQueryError as exc:
                exc.details["pair"] = pair.to_dict()
                raise exc.at(self.identity.table, operation) from None
            if record is None:
                return value
            cache[key] = record
        if not hasattr(self, "feature_diagnostics"):
            self.feature_diagnostics = []
        self.feature_diagnostics.append({"pair": pair.to_dict(), "reason": "feature_query_unavailable",
            "operation": operation, "mode": mode, "source_type": source.profile().column(name).native_type,
            "target_type": target.profile().column(target_name).native_type, **record, "cached": cached})
        return None

    def profile(self):
        from sqlalchemy import select, func, cast, String, Numeric, literal_column, case
        if self.profile_cache is not None:
            return self.profile_cache
        try:
            rows = int(self.query(select(func.count()).select_from(self.table))[0][0])
        except DatabaseQueryError as exc:
            raise exc.at(self.identity.table, "row_count") from None
        names = list(self.table.c.keys())
        try:
            sample = [[scalar(v) for v in row] for row in self.query(select(self.table).limit(5))]
        except DatabaseQueryError as exc:
            raise exc.at(self.identity.table, "sample") from None
        columns, bounds = [], {}
        batch_size = int(self.source_config.get("statistics_batch_size", 16))
        if batch_size < 1:
            raise ValueError("statistics_batch_size must be positive")
        dialect = self.backend.engine.dialect.name
        operations = []
        for name in names:
            col = self.table.c[name]
                # Append a sentinel so LEN retains trailing spaces.
            if dialect == "mssql":
                text_value = cast(col, __import__("sqlalchemy").UnicodeText)
                # LEN normally drops trailing spaces; append a sentinel first.
                length = func.len(text_value + literal_column("N'#'")) - 1
            elif dialect == "mysql":
                length = func.char_length(cast(col, String))
            else:
                length = func.char_length(cast(col, __import__("sqlalchemy").Text))
            operations.extend([(name, "nonnull", func.count(case((col.isnot(None), 1)))),
                               (name, "distinct", func.count(col.distinct())),
                               (name, "length", func.avg(cast(length, Numeric(38, 8)))),
                               (name, "minimum", func.min(col)), (name, "maximum", func.max(col))])
        values = {}
        self._statistics_unavailable = {}
        # A failed batch cannot identify an individual operation, so it does not count
        # toward the three isolated attempts. Each query owns a fresh transaction.
        for start in range(0, len(operations), batch_size * 5):
            batch = []
            for name, kind, expression in operations[start:start + batch_size * 5]:
                if kind != "nonnull" and self._cached_statistic(name, kind):
                    values[name, kind] = None
                else:
                    batch.append((name, kind, expression))
            if not batch:
                continue
            try:
                result = self.query(select(*(op[2] for op in batch)).select_from(self.table))[0]
                values.update({(name, kind): value for (name, kind, _), value in zip(batch, result)})
            except (UnsupportedOperation, DatabaseQueryError) as exc:
                if isinstance(exc, DatabaseQueryError) and exc.fatal:
                    raise exc.at(self.identity.table, "statistics_batch") from None
                for name, kind, expression in batch:
                    if kind != "nonnull":
                        values[name, kind] = (None if self._cached_statistic(name, kind) else
                            self._optional_statistic(name, kind, select(expression).select_from(self.table)))
                        continue
                    try:
                        values[name, kind] = self.query(select(expression).select_from(self.table))[0][0]
                    except DatabaseQueryError as exc:
                        raise exc.at(self.identity.table, kind, name) from None
        for name in names:
            nonnull = int(values[name, "nonnull"])
            cardinality = values[name, "distinct"]
            low, high = values[name, "minimum"], values[name, "maximum"]
            bounds[name] = (low, high)
            native = self.types[name]
            columns.append(ColumnProfile(name, self.ordinal[name], base_type(native), native,
                int(cardinality) if cardinality is not None else None, rows - nonnull,
                round(float(values[name, "length"]), 4) if values[name, "length"] is not None else None,
                scalar(low), scalar(high), type_family(native), nonnull,
                {"distinct": cardinality is not None, "equality": "unprobed",
                 "ordering": low is not None and high is not None, "metanome": "unprobed"}))
            if name in self._statistics_unavailable:
                columns[-1].capabilities["statistics_unavailable"] = self._statistics_unavailable[name]
        self.bounds = bounds
        self.profile_cache = TableProfile(self.identity, rows, columns, sample, self.primary_key)
        return self.profile_cache

    def is_unique(self, names):
        from sqlalchemy import select, func
        if not hasattr(self, "_unique_cache"):
            self._unique_cache = {}
        key = tuple(names)
        if key in self._unique_cache:
            return self._unique_cache[key]
        # GROUP BY groups NULLs together, matching HyUCC NULL_EQUALS_NULL:true.
        grouped = select(func.count()).select_from(self.table).group_by(*(self.table.c[n] for n in names)).having(func.count() > 1).limit(1)
        result = not self.query(grouped)
        self._unique_cache[key] = result
        return result

    def can_equal(self, name):
        from sqlalchemy import select
        column = self.profile().column(name)
        if column.capabilities["equality"] != "unprobed":
            return column.capabilities["equality"]
        col = self.table.c[name]
        try:
            self.query(select(col == col).select_from(self.table).where(col.isnot(None)).limit(1))
            column.capabilities["equality"] = True
        except UnsupportedOperation:
            column.capabilities["equality"] = False
        return column.capabilities["equality"]

    def is_ind(self, name, other, target_name):
        from sqlalchemy import select, literal
        self.require_same_connection(other)
        a, b = self.table.alias("fk_source"), other.table.alias("fk_target")
        ac, bc = a.c[name], b.c[target_name]
        matched = select(literal(1)).select_from(b).where(bc == ac).correlate(a).exists()
        missing = select(literal(1)).select_from(a).where(ac.isnot(None), ~matched).limit(1)
        return not self.query(missing)

    def require_same_connection(self, other):
        if not isinstance(other, SQLTable) or self.backend.connection_key != other.backend.connection_key:
            raise CrossConnectionError("SQL discovery requires one queryable connection; use SPIDER or import for cross-source candidates")

    def pair_statistics(self, name, other, target_name, *, verified=False):
        from sqlalchemy import select, func, literal, or_
        self.require_same_connection(other)
        pa, pb = self.profile(), other.profile()
        ca, cb = pa.column(name), pb.column(target_name)
        result = {"coverage": None, "out_of_range": None,
                  "table_ratio": round(pa.rows / pb.rows, 2) if pb.rows else None}
        if not ca.non_null_count or not cb.cardinality:
            return result
        a, b = self.table.alias("fk_source"), other.table.alias("fk_target")
        ac, bc = a.c[name], b.c[target_name]
        if verified and ca.cardinality is not None:
            result["coverage"] = round(ca.cardinality / cb.cardinality, 2)
        else:
            matched = select(literal(1)).select_from(a).where(ac == bc).correlate(b).exists()
            count = self.optional_pair_statistic(self, name, other, target_name, "coverage",
                select(func.count(bc.distinct())).select_from(b).where(matched), mode="column_equality")
            if count is not None:
                result["coverage"] = round(count / cb.cardinality, 2)
        low, high = self.bounds[name]
        if low is not None and high is not None:
            count = self.optional_pair_statistic(self, name, other, target_name, "out_of_range",
                select(func.count(bc.distinct())).select_from(b).where(or_(bc < low, bc > high)),
                mode="native_bounds")
            if count is not None:
                result["out_of_range"] = round(count / cb.cardinality, 2)
        return result


class SQLBackend:
    def __init__(self, config):
        from sqlalchemy import create_engine
        url = os.environ.get(config.get("url_env", "LLM_FK_DATABASE_URL"))
        if not url:
            raise ValueError("Set the source url_env environment variable")
        from sqlalchemy.engine import make_url
        parsed = make_url(url)
        connect_timeout = seconds(config.get("connect_timeout", 120), "source.connect_timeout")
        args = {}
        if connect_timeout:
            import math
            args["timeout" if parsed.get_backend_name() == "mssql" else "connect_timeout"] = math.ceil(connect_timeout)
        self.engine = create_engine(url, pool_pre_ping=True, hide_parameters=True, connect_args=args)
        self.connection_key = url  # Memory only: never persisted or logged.
        self.config = config
        expected = {"mysql": "mysql", "postgres": "postgresql", "sqlserver": "mssql"}[config["kind"]]
        if self.engine.dialect.name != expected:
            self.engine.dispose()
            raise ValueError(f"Expected {expected} URL")

    def query(self, statement):
        from sqlalchemy.exc import DBAPIError
        try:
            with self.engine.connect() as connection:
                timeout = seconds(self.config.get("query_timeout", 0), "source.query_timeout")
                deadline = getattr(self, "deadline", None)
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise TimeoutError("MinUCC search timed out")
                    timeout = min(timeout, remaining) if timeout else remaining
                timeout = timeout or 0
                import math
                if self.engine.dialect.name == "postgresql":
                    connection.exec_driver_sql(f"SET LOCAL statement_timeout = {math.ceil(timeout * 1000)}")
                elif self.engine.dialect.name == "mysql":
                    connection.exec_driver_sql(f"SET SESSION MAX_EXECUTION_TIME = {math.ceil(timeout * 1000)}")
                elif self.engine.dialect.name == "mssql":
                    connection.connection.connection.timeout = math.ceil(timeout)
                return connection.execute(statement).fetchall()
        except DBAPIError as exc:
            failure = DatabaseQueryError(self.engine.dialect.name, exc.orig)
            failure.fatal = failure.fatal or exc.connection_invalidated
            if unsupported_type_error(exc):
                unsupported = UnsupportedOperation("Database type does not support the requested operation")
                unsupported.signature, unsupported.details = failure.signature, failure.details
                if not failure.fatal:
                    raise unsupported from None
            # Do not expose SQL connection details or bound data in error reports.
            raise failure from None

    def tables(self):
        from sqlalchemy import inspect, Table, MetaData, Column, text
        config = self.config
        with self.engine.connect() as connection:
            inspector = inspect(connection)
            schemas = config.get("schemas") or [config.get("schema") or inspector.default_schema_name]
            for schema in schemas:
                yield from self._tables_in_schema(connection, inspector, schema)

    def _tables_in_schema(self, connection, inspector, schema):
        from sqlalchemy import Table, MetaData, Column, text
        config = self.config
        names = config.get("tables")
        if names is None:
            names = sorted(inspector.get_table_names(schema=schema))
        for name in names:
            # Reflect columns independently: broken PK/index reflection cannot block fallback.
            info = inspector.get_columns(name, schema=schema)
            table = Table(name, MetaData(), *(Column(c["name"], c["type"]) for c in info), schema=schema)
            pk = read_primary_key(self.engine, schema, name)
            # SQLAlchemy reflection order is usually ordinal order, but deleted
            # columns can leave gaps; preserve the actual database ordinal value.
            extra = ", COLUMN_TYPE" if self.engine.dialect.name == "mysql" else ", DATA_TYPE"
            if self.engine.dialect.name == "postgresql":
                extra += ", UDT_SCHEMA, UDT_NAME"
            ordinal_rows = connection.execute(text(
                "SELECT COLUMN_NAME, ORDINAL_POSITION" + extra + " FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE TABLE_SCHEMA = :schema AND TABLE_NAME = :table"), {"schema": schema, "table": name}).fetchall()
            ordinal = {r[0]: int(r[1]) for r in ordinal_rows}
            native = {r[0]: (r[3] + "." + r[4] if self.engine.dialect.name == "postgresql" and r[2] == "USER-DEFINED" else r[2]) for r in ordinal_rows}
            if not set(table.c.keys()) <= ordinal.keys():
                raise ValueError("Database did not return complete column ordinals")
            yield SQLTable(TableId(config["name"], config.get("database") or self.engine.url.database or "", schema or "", name),
                self, table, config, native, ordinal, list(pk))

    def close(self):
        self.engine.dispose()


def brute_force(table, columns, *, timeout=0, skip_unsupported=False):
    limit = seconds(timeout)
    deadline = monotonic() + limit if limit else float("inf")
    backend = table.backend if isinstance(table, SQLTable) else None
    previous = getattr(backend, "deadline", None)
    if backend is not None:
        backend.deadline = deadline if limit else None
    try:
        return _brute_force(table, columns, deadline, skip_unsupported)
    finally:
        if backend is not None:
            backend.deadline = previous


def _brute_force(table, columns, deadline, skip_unsupported):
    found = []
    unsupported = set()
    for size in range(1, len(columns) + 1):
        for key in combinations(columns, size):
            if unsupported.intersection(key):
                continue
            if monotonic() >= deadline:
                raise TimeoutError("MinUCC search timed out; partial results were not saved")
            if any(set(previous) <= set(key) for previous in found):
                continue
            try:
                unique = table.is_unique(key)
                if size == 1:
                    table.profile().column(key[0]).capabilities["grouping"] = True
            except UnsupportedOperation:
                if not skip_unsupported or size != 1:
                    raise
                unsupported.add(key[0])
                table.profile().column(key[0]).capabilities["grouping"] = False
                continue
            if monotonic() >= deadline:
                raise TimeoutError("MinUCC search timed out; partial results were not saved")
            if unique:
                found.append(list(key))
    return found
