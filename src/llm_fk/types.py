"""Versioned interchange types. Identities never depend on splitting dotted names."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from functools import cached_property
from .io import digest, read_json, write_json

SCHEMA_VERSION = 2


@dataclass(frozen=True, order=True)
class TableId:
    source: str
    database: str
    schema: str
    table: str

    @cached_property
    def key(self):
        return digest(asdict(self))


@dataclass(frozen=True, order=True)
class ColumnId:
    table: TableId
    column: str

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(TableId(**value["table"]), value["column"])


@dataclass(frozen=True, order=True)
class ForeignKey:
    source: ColumnId
    target: ColumnId

    @cached_property
    def key(self):
        return digest(self.to_dict())

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(ColumnId.from_dict(value["source"]), ColumnId.from_dict(value["target"]))


@dataclass
class ColumnProfile:
    name: str
    position: int
    data_type: str
    native_type: str
    cardinality: int | None
    null_count: int
    avg_length: float | None
    minimum: object = None
    maximum: object = None
    type_family: str = ""
    non_null_count: int | None = None
    capabilities: dict = field(default_factory=dict)


@dataclass
class TableProfile:
    identity: TableId
    rows: int
    columns: list[ColumnProfile]
    sample: list[list]
    declared_primary_key: list[str] = field(default_factory=list)

    def column(self, name):
        for item in self.columns:
            if item.name == name:
                return item
        raise ValueError(f"Unknown column {name!r} in {self.identity}")


@dataclass
class PreparedDataset:
    tables: list[TableProfile]
    inds: list[ForeignKey]
    min_uccs: dict[str, list[list[str]]]
    pair_features: dict[str, dict]
    candidates: list[ForeignKey] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    key_paths: dict[str, str] = field(default_factory=dict)
    ucc_status: dict[str, str] = field(default_factory=dict)
    diagnostics: list[dict] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    scope: str = "same_database"

    def table(self, identity):
        if getattr(self, "_table_cache_key", None) != (id(self.tables), len(self.tables)):
            self._table_cache = {t.identity: t for t in self.tables}
            self._table_cache_key = (id(self.tables), len(self.tables))
        try:
            return self._table_cache[identity]
        except KeyError:
            raise ValueError(f"Unknown table: {identity}") from None

    def to_dict(self):
        return asdict(self)

    @property
    def fingerprint(self):
        return digest(self.to_dict())

    def validate(self):
        self._table_cache_key = None
        from .scope import validate_scope, in_scope
        validate_scope(self.scope)
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported prepared schema version; rerun preprocess to create a supported artifact")
        table_ids = [t.identity for t in self.tables]
        if len(set(table_ids)) != len(table_ids):
            raise ValueError("Duplicate table identities")
        if len(set(self.inds)) != len(self.inds):
            raise ValueError("Duplicate INDs")
        for table in self.tables:
            names = [c.name for c in table.columns]
            if len(set(names)) != len(names) or table.rows < 0:
                raise ValueError("Invalid table profile")
            if len(table.sample) > 5 or any(len(row) != len(names) for row in table.sample):
                raise ValueError("Invalid sample shape")
            if table.identity.key not in self.min_uccs:
                raise ValueError("Missing MinUCC result for table")
            keys = self.min_uccs[table.identity.key]
            for key in keys:
                if not key or len(set(key)) != len(key) or not set(key) <= set(names):
                    raise ValueError("Invalid MinUCC columns")
                if any(set(other) < set(key) for other in keys):
                    raise ValueError("Non-minimal UCC supplied")
        if not set(self.inds) <= set(self.candidates):
            raise ValueError("INDs must be a subset of candidates")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Duplicate candidates")
        if {p for p in self.candidates if self.evidence.get(p.key) in {"verified", "imported"}} != set(self.inds):
            raise ValueError("Candidate evidence and confirmed INDs disagree")
        for pair in self.candidates:
            if not in_scope(pair, self.scope):
                raise ValueError("Candidate outside prepared relationship scope")
            for col in (pair.source, pair.target):
                self.table(col.table).column(col.column)
            if pair.source == pair.target:
                raise ValueError("A column cannot reference itself")
            if pair.key not in self.pair_features:
                raise ValueError("Missing pair features")
            if self.evidence.get(pair.key) not in {"verified", "imported", "schema"}:
                raise ValueError("Missing candidate evidence")
        for table in self.tables:
            names = {c.name for c in table.columns}
            pk = table.declared_primary_key
            if len(pk) != len(set(pk)) or not set(pk) <= names:
                raise ValueError("Invalid declared primary key")
            for column in table.columns:
                if column.position < 0 or not 0 <= column.null_count <= table.rows:
                    raise ValueError("Invalid column ordinal or null count")
                if column.cardinality is not None and not 0 <= column.cardinality <= table.rows - column.null_count:
                    raise ValueError("Invalid column cardinality")
        for target in {p.target.table for p in self.candidates}:
            if self.key_paths.get(target.key) not in {"declared_primary_key", "min_ucc", "schema"}:
                raise ValueError("Missing target key path")
            if self.key_paths[target.key] == "declared_primary_key" and not self.table(target).declared_primary_key:
                raise ValueError("Declared-primary-key path requires a primary key")

    def save(self, directory):
        self.validate()
        write_json(Path(directory) / "prepared.json", self.to_dict())

    @classmethod
    def load(cls, path):
        path = Path(path)
        value = read_json(path / "prepared.json" if path.is_dir() else path)
        if value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported prepared schema version; rerun preprocess to create a supported artifact")
        tables = [TableProfile(TableId(**t["identity"]), t["rows"],
                               [ColumnProfile(**c) for c in t["columns"]], t["sample"], t.get("declared_primary_key", []))
                  for t in value["tables"]]
        result = cls(tables, [ForeignKey.from_dict(p) for p in value["inds"]],
                     value["min_uccs"], value["pair_features"],
                     [ForeignKey.from_dict(p) for p in value["candidates"]], value["evidence"],
                     value["key_paths"], value["ucc_status"], value.get("diagnostics", []), value["schema_version"],
                     value.get("scope", "same_database"))
        result.validate()
        return result


@dataclass
class DetectionResult:
    foreign_keys: list[ForeignKey]
    candidates: list[ForeignKey]
    domain_knowledge: str | dict
    usage: dict
    status: str = "complete"

    def to_dict(self):
        return asdict(self)
