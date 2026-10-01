"""Database-first preprocessing; inference consumes only the saved prepared artifact."""
from itertools import product
from collections import defaultdict
from ..scope import database_key, in_scope, validate_scope
from .progress import track
from ..config import load_config
from ..io import read_json
from ..types import PreparedDataset, ColumnId, ForeignKey
from .database import SQLTable, UnsupportedOperation, CrossConnectionError, brute_force
from .metanome import TableResolver, records, parse_ind, parse_ucc, run_algorithm, algorithm_session
from .rules import Rules
from .sources import open_sources


def discovery_config(config):
    value = dict(config)
    legacy_import = value.get("mode") == "import"
    ind, ucc = dict(value.get("ind", {})), dict(value.get("ucc", {}))
    ind.setdefault("method", "import" if legacy_import else "spider")
    ucc.setdefault("method", "import" if legacy_import else "hyucc")
    ind.setdefault("path", value.get("inds"))
    ucc.setdefault("path", value.get("uccs"))
    if ind["method"] not in {"spider", "sql", "import", "none"}:
        raise ValueError("discovery.ind.method must be spider, sql, import or none")
    if ucc["method"] not in {"hyucc", "brute_force", "import", "none"}:
        raise ValueError("discovery.ucc.method must be hyucc, brute_force, import or none")
    for section in (ind, ucc):
        if section["method"] == "import" and not section.get("path"):
            raise ValueError("Imported discovery results require a path")
    return value, ind, ucc


def preprocess(config, output=None):
    with track(output) as progress:
        return _preprocess(load_config(config), output, progress)


def _preprocess(config, output, progress):
    scope = validate_scope(config.get("scope", {}).get("mode", "same_database"))
    rules = Rules(**config.get("rules", {}))
    prefer_pk = config.get("keys", {}).get("prefer_declared_primary_key", False)
    if not isinstance(prefer_pk, bool):
        raise ValueError("keys.prefer_declared_primary_key must be boolean")
    discovery, ind_config, ucc_config = discovery_config(config.get("discovery", {}))
    with algorithm_session(discovery) as discovery, open_sources(config.get("sources", [])) as raw_tables:
        if not raw_tables:
            raise ValueError("At least one source table is required")
        tables = []
        for raw in raw_tables:
            progress.update("profiles", table=raw.identity.table, completed=len(tables), total=len(raw_tables))
            tables.append(raw.profile())
        progress.artifact("profiles", [__import__("dataclasses").asdict(t) for t in tables])
        table_map = {t.identity: t for t in tables}
        raw_map = {t.identity: t for t in raw_tables}
        diagnostics = []
        columns = [ColumnId(t.identity, c.name) for t in tables for c in t.columns
                   if rules.column_reason(t, c) is None]
        for table in tables:
            for col in table.columns:
                reason = rules.column_reason(table, col)
                if reason:
                    diagnostics.append({"column": ColumnId(table.identity, col.name).to_dict(), "reason": reason})

        def allowed(pair):
            a, b = table_map[pair.source.table], table_map[pair.target.table]
            return in_scope(pair, scope) and rules.pair_reason(pair, a, b) is None

        def has_values(column):
            table = table_map[column.table]
            return table.rows > 0 and bool(table.column(column.column).non_null_count)

        def has_data(pair):
            return has_values(pair.source) and has_values(pair.target)

        groups = defaultdict(list)
        for col in columns:
            groups[database_key(col.table) if scope == "same_database" else "all"].append(col)

        def structural_pairs():
            for a, b in (pair for group in groups.values() for pair in product(group, repeat=2)):
                pair = ForeignKey(a, b)
                if allowed(pair):
                    yield pair

        aliases = read_json(discovery["table_map"]) if discovery.get("table_map") else {}
        resolve = TableResolver(tables, aliases)
        method = ind_config["method"]
        # IND algorithm extension point: SPIDER/SQL currently discover exact INDs.
        # For approximate INDs, add/switch the backend here and extend discovery_config.
        # Define the violation tolerance and propagate approximate evidence downstream;
        # imported pairs are currently treated as established inclusion evidence.
        # rules.target_cardinality_min filters target uniqueness, not IND violations.
        progress.update("ind", completed=0, table="")
        if method == "none":
            discovered = []
        elif method == "import":
            discovered = parse_ind(records(ind_config["path"]), resolve)
        elif method == "spider":
            selections = {}
            for col in columns:
                if table_map[col.table].rows and table_map[col.table].column(col.column).non_null_count:
                    selections.setdefault(col.table.key, []).append(col.column)
            discovered = []
            input_groups = defaultdict(list)
            for raw in raw_tables:
                if raw.identity.key in selections:
                    input_groups[database_key(raw.identity) if scope == "same_database" else "all"].append(raw)
            for index, group in enumerate(input_groups.values()):
                group_results = run_algorithm(discovery, "ind", group, tables, selections)
                discovered.extend(group_results)
                progress.update("ind", completed=index + 1, total=len(input_groups))
                progress.artifact("inds-group-" + str(index), [p.to_dict() for p in group_results])
        else:
            discovered = []
            for pair in structural_pairs():
                ra, rb = raw_map[pair.source.table], raw_map[pair.target.table]
                if isinstance(ra, SQLTable) or isinstance(rb, SQLTable):
                    if not isinstance(ra, SQLTable) or not isinstance(rb, SQLTable):
                        raise ValueError("SQL cannot compare database and CSV sources; use SPIDER, import or none")
                    ra.require_same_connection(rb)
                if not has_data(pair):
                    continue
                ca = table_map[pair.source.table].column(pair.source.column)
                cb = table_map[pair.target.table].column(pair.target.column)
                if ca.cardinality is not None and cb.cardinality is not None and ca.cardinality > cb.cardinality:
                    continue
                try:
                    if raw_map[pair.source.table].is_ind(pair.source.column, raw_map[pair.target.table], pair.target.column):
                        discovered.append(pair)
                except UnsupportedOperation:
                    diagnostics.append({"pair": pair.to_dict(), "reason": "ind_equality_unsupported"})
        confirmed = set()
        for pair in discovered:
            for col in (pair.source, pair.target):
                if col.table not in table_map:
                    raise ValueError("IND refers to an unknown table")
                table_map[col.table].column(col.column)
            reason = rules.pair_reason(pair, table_map[pair.source.table], table_map[pair.target.table]) if in_scope(pair, scope) else "outside_scope"
            if reason:
                diagnostics.append({"pair": pair.to_dict(), "reason": reason})
            if reason is None and has_data(pair):
                confirmed.add(pair)
        candidates = set(confirmed)
        # An empty source set is contained in any target set. Retain such pairs
        # as schema evidence, but never revive a nonempty source -> empty target
        # after IND filtering. The explicit no-IND mode still skips containment.
        candidates.update(p for p in structural_pairs() if method == "none" or not has_values(p.source))
        candidates = sorted(candidates)
        progress.artifact("inds", [p.to_dict() for p in sorted(confirmed)])
        for pair in candidates:
            target = table_map[pair.target.table]
            col = target.column(pair.target.column)
            if rules.target_cardinality_filter and (not target.rows or col.cardinality is None):
                diagnostics.append({"pair": pair.to_dict(), "reason": "target_cardinality_unavailable"})
        evidence = {p.key: ("imported" if method == "import" else "verified") if p in confirmed else "schema" for p in candidates}
        uccs = {t.identity.key: [] for t in tables}
        statuses = {t.identity.key: "not_targeted" for t in tables}
        paths, imported_uccs = {}, None
        for identity in sorted({p.target.table for p in candidates}):
            table, raw = table_map[identity], raw_map[identity]
            progress.update("ucc", table=identity.table, completed=len(paths))
            key = identity.key
            if prefer_pk and table.declared_primary_key:
                paths[key], statuses[key] = "declared_primary_key", "skipped_declared_primary_key"
                continue
            no_values = all(c.non_null_count == 0 for c in table.columns)
            if not table.rows or no_values or ucc_config["method"] == "none":
                paths[key] = "schema"
                statuses[key] = "empty_table" if not table.rows else "all_null_table" if no_values else "disabled"
                continue
            paths[key] = "min_ucc"
            if ucc_config["method"] == "import":
                if imported_uccs is None:
                    imported_uccs = parse_ucc(records(ucc_config["path"]), resolve, tables)
                uccs[key] = imported_uccs[key]
                statuses[key] = "imported"
            elif ucc_config["method"] == "hyucc":
                uccs[key] = run_algorithm(discovery, "ucc", [raw], tables)[key]
                statuses[key] = "unsupported_columns" if any(c.capabilities.get("metanome") is False for c in table.columns) else "complete"
            else:
                names = [col.name for col in table.columns]
                uccs[key] = brute_force(raw, names, timeout=ucc_config.get("timeout", discovery.get("timeout", 0)), skip_unsupported=True)
                statuses[key] = "unsupported_columns" if any(c.capabilities.get("grouping") is False for c in table.columns) else "complete"
                if statuses[key] != "complete":
                    diagnostics.append({"table": key, "reason": "ucc_unsupported_columns"})
            if statuses[key] == "unsupported_columns" and not uccs[key]:
                paths[key] = "schema"
            progress.artifact("ucc-" + key, [{"table": __import__("dataclasses").asdict(identity), "columns": cols} for cols in uccs[key]])
        features = {}
        for index, pair in enumerate(candidates):
            if index % 100 == 0:
                progress.update("features", completed=index, total=len(candidates), table=pair.source.table.table)
            a, b = raw_map[pair.source.table], raw_map[pair.target.table]
            try:
                features[pair.key] = a.pair_statistics(pair.source.column, b, pair.target.column, verified=pair in confirmed)
            except CrossConnectionError:
                from .statistics import cross_statistics
                features[pair.key] = cross_statistics(a, pair.source.column, b, pair.target.column, verified=pair in confirmed)
                if any(features[pair.key][k] is None for k in ("coverage", "out_of_range")):
                    diagnostics.append({"pair": pair.to_dict(), "reason": "cross_connection_feature_unavailable"})
            missing = [name for name, value in features[pair.key].items() if value is None]
            if missing:
                diagnostics.append({"pair": pair.to_dict(), "reason": "feature_unavailable", "features": missing})
        for raw in raw_tables:
            diagnostics.extend(getattr(raw, "feature_diagnostics", []))
        for table in tables:
            for col in table.columns:
                for operation, failure in col.capabilities.get("statistics_unavailable", {}).items():
                    diagnostics.append({"column": ColumnId(table.identity, col.name).to_dict(),
                        "reason": "statistic_unavailable", "operation": operation,
                        "native_type": col.native_type, **failure})
                if col.capabilities.get("metanome") is False:
                    diagnostics.append({"column": ColumnId(table.identity, col.name).to_dict(), "reason": "jdbc_encoding_unsupported"})
        prepared = PreparedDataset(tables, sorted(confirmed), uccs, features, candidates, evidence, paths, statuses, diagnostics, scope=scope)
        prepared.validate()
        if output is not None:
            prepared.save(output)
        return prepared
