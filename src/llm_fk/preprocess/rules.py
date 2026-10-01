"""Semantic filtering is separate from database operation capabilities."""
from dataclasses import dataclass, field
import re


def base_type(native):
    name = re.sub(r"\([^)]*\)", "", native.lower()).strip()
    return re.sub(r"\s+(unsigned|zerofill)\b", "", name).strip()


def type_family(native):
    name = base_type(native)
    for family, members in {
        "integer": {"int", "integer", "bigint", "smallint", "tinyint", "mediumint", "serial", "bigserial"},
        "numeric": {"decimal", "numeric", "number", "money", "smallmoney"},
        "float": {"float", "double", "double precision", "real"},
        "boolean": {"boolean", "bool", "bit"},
        "string": {"string", "varchar", "nvarchar", "char", "nchar", "text", "ntext", "character varying", "character"},
        "uuid": {"uuid", "uniqueidentifier"},
        "date": {"date"},
        "datetime": {"datetime", "datetime2", "smalldatetime", "timestamp", "timestamp without time zone"},
        "datetime_tz": {"datetimeoffset", "timestamp with time zone"},
        "time": {"time", "time without time zone"},
        "binary": {"binary", "varbinary", "bytea", "blob", "image"},
    }.items():
        if name in members:
            return family
    return name


@dataclass
class Rules:
    allow_same_table: bool = True
    exclude_empty_tables: bool = True
    exclude_all_null_columns: bool = True
    type_matching: str = "strict"
    exclude_unsuitable_types: bool = True
    target_cardinality_filter: bool = False
    target_cardinality_min: float = 0.9
    target_not_null_filter: bool = False
    unsuitable_types: list[str] = field(default_factory=lambda: ["float", "double", "real", "bool", "boolean", "bit", "decimal"])

    def __post_init__(self):
        if self.type_matching not in {"strict", "compatible", "off"}:
            raise ValueError("rules.type_matching must be strict, compatible or off")
        if isinstance(self.target_cardinality_min, bool) or not isinstance(self.target_cardinality_min, (float, int)) or not 0 <= self.target_cardinality_min <= 1:
            raise ValueError("rules.target_cardinality_min must be between 0 and 1")
        for name in ("allow_same_table", "exclude_empty_tables", "exclude_all_null_columns", "exclude_unsuitable_types", "target_cardinality_filter", "target_not_null_filter"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"rules.{name} must be boolean")
        self.unsuitable_types = [base_type(t) for t in self.unsuitable_types]

    def column_reason(self, table, column):
        if self.exclude_empty_tables and table.rows == 0:
            return "empty_table"
        if self.exclude_all_null_columns and table.rows > 0 and column.null_count == table.rows:
            return "all_null_column"
        if self.exclude_unsuitable_types and column.data_type in self.unsuitable_types:
            return "unsuitable_type"
        return None

    def pair_reason(self, pair, a, b):
        if pair.source == pair.target:
            return "self_column"
        if not self.allow_same_table and a.identity == b.identity:
            return "same_table"
        ca, cb = a.column(pair.source.column), b.column(pair.target.column)
        for table, col in ((a, ca), (b, cb)):
            reason = self.column_reason(table, col)
            if reason:
                return reason
        if self.type_matching == "strict" and ca.data_type != cb.data_type:
            return "type_mismatch"
        if self.type_matching == "compatible" and ca.type_family != cb.type_family:
            return "type_mismatch"
        if b.rows and self.target_cardinality_filter and cb.cardinality is not None:
            if cb.cardinality / b.rows < self.target_cardinality_min:
                return "target_cardinality_below_threshold"
        if b.rows and self.target_not_null_filter and cb.null_count:
            return "target_contains_null"
        return None
