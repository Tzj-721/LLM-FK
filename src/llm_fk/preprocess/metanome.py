"""Thin external Metanome CLI adapter and result readers. No discovery algorithms."""
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile
from contextlib import contextmanager
from ..io import read_json
from .timeouts import seconds, algorithm_timeout, process
from ..types import ColumnId, ForeignKey, TableId


def algorithm_paths(config, kind):
    required = ["cli_jar", "spider_jar" if kind == "ind" else "hyucc_jar"]
    paths = []
    for key in required:
        value = config.get(key)
        if not value or not Path(value).is_file():
            raise ValueError(f"Provide an existing discovery.{key}; see README.md (Java and Metanome)")
        paths.append(str(Path(value).resolve()))
    return paths


def validate_algorithm_options(config):
    for key in ("spider", "hyucc"):
        options = config.get(key + "_config", [])
        options = [options] if isinstance(options, str) else options
        for option in options:
            name, separator, value = option.partition(":")
            fixed = {"INPUT_ROW_LIMIT": "-1"}
            if key == "hyucc":
                fixed.update(MAX_UCC_SIZE="-1", NULL_EQUALS_NULL="true", ENABLE_MEMORY_GUARDIAN="false")
            allowed = {"MEMORY_CHECK_FREQUENCY", "MAX_MEMORY_USAGE_PERCENTAGE"} if key == "spider" else {"VALIDATE_PARALLEL"}
            if not separator or (name in fixed and value != fixed[name]) or (name not in fixed and name not in allowed):
                raise ValueError("Algorithm options must preserve complete discovery and NULL_EQUALS_NULL:true")
    if config.get("cli_options"):
        raise ValueError("Arbitrary CLI overrides are disabled; configure discovery settings explicitly")


@contextmanager
def algorithm_session(config):
    """Compile the bridge at most once per preprocessing run, then remove it."""
    parent = config.get("temp_directory")
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llm-fk-bridge-", dir=parent) as build:
        yield {**config, "_bridge_build_directory": str(Path(build).resolve())}


def run_algorithm(config, kind, inputs, profiles, columns=None):
    """Execute SPIDER once or HyUCC for one table. Database inputs never become CSV."""
    from .sources import RawTable
    from .database import SQLTable
    validate_algorithm_options(config)
    if not inputs:
        return [] if kind == "ind" else {t.identity.key: [] for t in profiles}
    algorithm_paths(config, kind)
    if kind == "ucc" and len(inputs) != 1:
        raise ValueError("HyUCC operates on one table per invocation")
    parent = config.get("temp_directory")
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="llm-fk-metanome-", dir=parent) as temporary:
        directory = Path(temporary).resolve()
        files, aliases, descriptions = [], {}, []
        marker = config.get("null_marker", "__LLM_FK_NULL__")
        for raw in inputs:
            names = (columns or {}).get(raw.identity.key) or [c.name for c in next(t for t in profiles if t.identity == raw.identity).columns]
            alias = raw.identity.key
            description = {"name": alias, "columns": names}
            aliases[alias] = asdict(raw.identity)
            if isinstance(raw, RawTable):
                frame = raw.frame[names].copy()
                # Metanome compares text: canonicalize numeric CSV values exactly,
                # without normalizing string identifiers such as 001.
                from decimal import Decimal
                import pandas as pd
                table_profile = next(t for t in profiles if t.identity == raw.identity)
                for name in names:
                    if table_profile.column(name).type_family in {"integer", "numeric", "float"}:
                        def canonical(value):
                            if pd.isna(value): return None
                            number = Decimal(str(value))
                            if not number.is_finite(): raise ValueError("Metanome input contains a non-finite number")
                            rendered = format(number, "f")
                            return (rendered.rstrip("0").rstrip(".") if "." in rendered else rendered) if number else "0"
                        frame[name] = frame[name].map(canonical)
                if any(frame[c].dropna().astype(str).eq(marker).any() for c in names):
                    raise ValueError("A data value equals discovery.null_marker")
                path = directory / (alias + ".csv")
                frame.to_csv(path, index=False, encoding="utf-8", na_rep=marker)
                files.append(path)
                for label in (path.name, str(path)):
                    aliases[label] = asdict(raw.identity)
                description.update(file=str(path), null_marker=marker)
            elif isinstance(raw, SQLTable):
                from sqlalchemy import select
                source = raw.source_config
                url_env = source.get("jdbc_url_env")
                if not url_env or not os.environ.get(url_env):
                    raise ValueError("SPIDER/HyUCC database input requires source.jdbc_url_env")
                description.update(url_env=url_env,
                    query=str(select(*(raw.table.c[n] for n in names)).compile(dialect=raw.backend.engine.dialect)),
                    fetch_size=source.get("jdbc_fetch_size", 1000), query_timeout=seconds(source.get("jdbc_query_timeout", source.get("query_timeout", 0))) or 0,
                    connect_timeout=seconds(source.get("connect_timeout", 120)) or 0)
                description.update(
                    column_sql=[str(raw.table.c[n].compile(dialect=raw.backend.engine.dialect)) for n in names],
                    from_sql=raw.backend.engine.dialect.identifier_preparer.format_table(raw.table),
                    probe_queries=[str(select(raw.table.c[n]).where(raw.table.c[n].isnot(None)).limit(1).compile(
                        dialect=raw.backend.engine.dialect, compile_kwargs={"literal_binds": True})) for n in names])
                for key in ("user", "password"):
                    if source.get("jdbc_" + key + "_env"):
                        description[key + "_env"] = source["jdbc_" + key + "_env"]
            descriptions.append(description)
        output = directory / "discovered"
        if len(files) == len(inputs):
            command_inputs = files
            if sum(len(str(p)) + 3 for p in files) > 16000:
                listing = directory / "inputs.txt"
                listing.write_text("\n".join(map(str, files)), encoding="utf-8")
                command_inputs = ["load:" + str(listing)]
            run_command(build_command(config, kind, command_inputs, output), directory, algorithm_timeout(config, kind))
            rows = []
            for path in directory.rglob("discovered*"):
                if path.is_file() and path.name.endswith(("_inds", "_uccs", "_ind", "_ucc", ".jsonl")):
                    rows.extend(records(path))
        else:
            rows = run_bridge(config, kind, descriptions, directory)
        resolve = TableResolver(profiles, aliases)
        for raw in inputs:
            table = next(t for t in profiles if t.identity == raw.identity)
            for name in (columns or {}).get(raw.identity.key, [c.name for c in table.columns]):
                table.column(name).capabilities["metanome"] = True
        for row in rows:
            if row.get("type") == "unsupported_column":
                identity = resolve(row["table"])
                table = next(t for t in profiles if t.identity == identity)
                table.column(row["column"]).capabilities["metanome"] = False
        rows = [row for row in rows if row.get("type") != "unsupported_column"]
        return parse_ind(rows, resolve) if kind == "ind" else parse_ucc(rows, resolve, profiles)


def run_bridge(config, kind, tables, directory):
    """Compile the tiny adapter against installed JARs; pass only env names via stdin."""
    from importlib.resources import files
    paths = algorithm_paths(config, "ind") + algorithm_paths(config, "ucc")[1:]
    for path in config.get("jdbc_jars", []):
        if not Path(path).is_file():
            raise ValueError("JDBC driver JAR does not exist")
        paths.insert(0, str(Path(path).resolve()))
    classpath = os.pathsep.join(paths)
    build_directory = Path(config.get("_bridge_build_directory", directory))
    source = build_directory / "MetanomeBridge.java"
    compiler = config.get("javac", "javac")
    if not (build_directory / "MetanomeBridge.class").exists():
        source.write_text(files(__package__).joinpath("java/MetanomeBridge.java").read_text(encoding="utf-8"), encoding="utf-8")
        run_command([compiler, "-encoding", "UTF-8", "-cp", classpath, "-d", str(build_directory), str(source)], directory, seconds(config.get("compile_timeout", 120)))
    output = directory / "results.jsonl"
    payload = {"algorithm": kind, "tables": tables, "output": str(output),
               "temp": str(directory / "spider-sort"), "memory_percentage": config.get("memory_percentage", 60)}
    options = config.get(("spider" if kind == "ind" else "hyucc") + "_config", [])
    payload["options"] = dict(o.split(":", 1) for o in ([options] if isinstance(options, str) else options))
    command = [config.get("java", "java"), *config.get("java_options", ["-Xmx4g"]),
               "-cp", str(build_directory) + os.pathsep + classpath, "MetanomeBridge"]
    result = process(command, input=json.dumps(payload), cwd=directory, timeout=algorithm_timeout(config, kind))
    if result.returncode:
        trace = "\n".join(line for line in result.stderr.splitlines() if line.startswith("Bridge:"))
        raise RuntimeError(f"Metanome JDBC bridge failed (exit {result.returncode}); no fallback was used\n{trace[-3000:]}")
    if not output.exists():
        raise RuntimeError("Metanome bridge did not produce its result stream")
    return records(output)


def records(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("# TABLES"):
        return indexed_records(text)
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


class TableResolver:
    def __init__(self, tables, aliases=None):
        self.tables = [t.identity for t in tables]
        self.aliases = {name: TableId(**value) for name, value in (aliases or {}).items()}
        if not set(self.aliases.values()) <= set(self.tables):
            raise ValueError("Table map refers to unknown tables")

    def __call__(self, name):
        if isinstance(name, dict):
            table = TableId(**name)
            if table not in self.tables:
                raise ValueError(f"Unknown table identity: {table}")
            return table
        if name in self.aliases:
            return self.aliases[name]
        candidates = [t for t in self.tables if name in {t.table, t.key}]
        if len(candidates) != 1:
            raise ValueError(f"Unknown or ambiguous table {name!r}; supply discovery.table_map")
        return candidates[0]


def parse_ind(rows, resolve):
    result = set()
    for row in rows:
        if "source" in row:
            pair = ForeignKey.from_dict(row)
        elif "dependent" in row or "dependant" in row:
            a, b = row.get("dependent", row.get("dependant"))["columnIdentifiers"], row["referenced"]["columnIdentifiers"]
            if len(a) != 1 or len(b) != 1:
                continue  # The elementary-reference formulation only uses unary INDs.
            pair = ForeignKey(ColumnId(resolve(a[0]["tableIdentifier"]), a[0]["columnIdentifier"]),
                              ColumnId(resolve(b[0]["tableIdentifier"]), b[0]["columnIdentifier"]))
        else:
            pair = ForeignKey(ColumnId(resolve(row["Table_A"]), row["Column_A"]),
                              ColumnId(resolve(row["Table_B"]), row["Column_B"]))
        result.add(pair)
    return sorted(result)


def parse_ucc(rows, resolve, tables):
    result = {t.identity.key: [] for t in tables}
    for row in rows:
        if "columnCombination" in row or "uniqueColumnCombination" in row:
            value = row.get("columnCombination", row.get("uniqueColumnCombination"))
            cols = value["columnIdentifiers"]
            identities = {resolve(c["tableIdentifier"]) for c in cols}
            if len(identities) != 1:
                raise ValueError("A UCC must belong to one table")
            table = identities.pop()
            keys = [[c["columnIdentifier"] for c in cols]]
        else:
            table = resolve(row["table"])
            if "columns" in row:
                keys = [row["columns"]]
            else:
                text = row.get("ucc", "")
                keys = [[c.strip() for c in key.split(",")] for key in text.split(";") if key.strip() and key.strip().upper() != "NULL"]
        if table.key not in result:
            raise ValueError("UCC for unknown table")
        for key in keys:
            if not isinstance(key, list) or not key or any(not isinstance(c, str) for c in key):
                raise ValueError("UCC columns must be a nonempty list of names")
            if key not in result[table.key]:
                result[table.key].append(key)
    for keys in result.values():
        keys.sort(key=lambda columns: (len(columns), columns))
    return result


def build_command(config, algorithm, files, output, *, platform=None):
    validate_algorithm_options(config)
    separator = ";" if (platform or os.name) == "nt" else ":"
    key = "spider" if algorithm == "ind" else "hyucc"
    classname = "de.metanome.algorithms.spider.SPIDERFile" if key == "spider" else "de.metanome.algorithms.hyucc.HyUCC"
    command = [config.get("java", "java"), *config.get("java_options", ["-Xmx4g"]), "-cp",
               separator.join([str(config["cli_jar"]), str(config[key + "_jar"])]),
               "de.metanome.cli.App", "--algorithm", classname,
               "--files", *map(str, files), "--file-key",
               "INPUT_FILES" if key == "spider" else "INPUT_GENERATOR",
               "--header", "--separator", ",", "--null", config.get("null_marker", "__LLM_FK_NULL__"),
               "--output", "file:" + Path(output).name]
    options = config.get(key + "_config", [])
    options = [options] if isinstance(options, str) else list(options)
    required = ["INPUT_ROW_LIMIT:-1"]
    if key == "hyucc":
        required += ["NULL_EQUALS_NULL:true", "MAX_UCC_SIZE:-1", "ENABLE_MEMORY_GUARDIAN:false"]
    options += [option for option in required if option not in options]
    if options:
        command.extend(["--algorithm-config", *([options] if isinstance(options, str) else options)])
    command.extend(config.get("cli_options", []))
    return command


def run_command(command, workdir, timeout):
    result = process(command, cwd=workdir, timeout=seconds(timeout or 0))
    if result.returncode:
        raise RuntimeError(f"Metanome exited with code {result.returncode}: {result.stderr[-2000:]}")


def discover(config, raw_tables, profiles):
    """Compatibility helper; new orchestration uses independent IND/UCC methods."""
    if config.get("mode") == "import":
        resolve = TableResolver(profiles, read_json(config["table_map"]) if config.get("table_map") else {})
        return parse_ind(records(config["inds"]), resolve), parse_ucc(records(config["uccs"]), resolve, profiles)
    active = [r for r in raw_tables if next(t for t in profiles if t.identity == r.identity).rows]
    inds = run_algorithm(config, "ind", active, profiles)
    uccs = {t.identity.key: [] for t in profiles}
    for raw in active:
        uccs[raw.identity.key] = run_algorithm(config, "ucc", [raw], profiles)[raw.identity.key]
    return inds, uccs


def indexed_records(text):
    """Metanome indexed unary INDs. Only the numeric table-ID separator is split."""
    tables, columns, result = {}, {}, []
    section = None
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            section = line.strip()
        elif section == "# TABLES":
            name, key = line.rsplit("\t", 1)
            if key in tables:
                raise ValueError("Duplicate Metanome table ID")
            tables[key] = name
        elif section in {"# COLUMN", "# COLUMNS"}:
            name, key = line.rsplit("\t", 1)
            table_id, separator, col = name.partition(".")
            if not separator or table_id not in tables or key in columns:
                raise ValueError("Invalid Metanome column mapping")
            columns[key] = (tables[table_id], col)
        elif section == "# RESULTS":
            left, right = line.split("[=")
            a, b = columns[left.strip()], columns[right.strip()]
            result.append(dict(Table_A=a[0], Column_A=a[1], Table_B=b[0], Column_B=b[1]))
        else:
            raise ValueError("Unknown Metanome indexed section")
    if section != "# RESULTS":
        raise ValueError("Missing Metanome results section")
    return result
