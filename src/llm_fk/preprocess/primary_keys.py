"""Read declared PRIMARY KEYs, preserving constraint ordinal order."""


def metadata_unavailable(exc):
    from sqlalchemy.exc import NotSupportedError
    if isinstance(exc, (NotImplementedError, NotSupportedError)):
        return True
    original = getattr(exc, "orig", exc)
    code = getattr(original, "pgcode", None) or getattr(original, "sqlstate", None)
    args = getattr(original, "args", ())
    return code in {"42501", "0A000"} or (args and args[0] in {1142, 1143})


CATALOG_SQL = {
    "mysql": """SELECT k.COLUMN_NAME FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS t
        JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE k ON t.CONSTRAINT_SCHEMA=k.CONSTRAINT_SCHEMA
        AND t.TABLE_NAME=k.TABLE_NAME AND t.CONSTRAINT_NAME=k.CONSTRAINT_NAME
        WHERE t.CONSTRAINT_TYPE='PRIMARY KEY' AND t.TABLE_SCHEMA=:schema AND t.TABLE_NAME=:table
        ORDER BY k.ORDINAL_POSITION""",
    "postgresql": """SELECT a.attname FROM pg_catalog.pg_constraint c
        JOIN pg_catalog.pg_class t ON t.oid=c.conrelid
        JOIN pg_catalog.pg_namespace n ON n.oid=t.relnamespace
        CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, ordinal)
        JOIN pg_catalog.pg_attribute a ON a.attrelid=t.oid AND a.attnum=k.attnum
        WHERE c.contype='p' AND n.nspname=:schema AND t.relname=:table ORDER BY k.ordinal""",
    "mssql": """SELECT c.name FROM sys.key_constraints k
        JOIN sys.tables t ON t.object_id=k.parent_object_id
        JOIN sys.schemas s ON s.schema_id=t.schema_id
        JOIN sys.index_columns i ON i.object_id=t.object_id AND i.index_id=k.unique_index_id
        JOIN sys.columns c ON c.object_id=t.object_id AND c.column_id=i.column_id
        WHERE k.type='PK' AND s.name=:schema AND t.name=:table AND i.key_ordinal>0
        ORDER BY i.key_ordinal""",
}


def read_primary_key(engine, schema, table):
    """Read declared keys, not inferred UCCs or column-name heuristics.

    Try dialect reflection first, then ordered system catalogs. MySQL also has
    a SHOW INDEX fallback. Catalog visibility still requires metadata privileges:
    a driver may return no visible rows without raising a permission error.
    """
    from sqlalchemy import inspect, text
    from sqlalchemy.exc import DBAPIError
    failed = False
    # Each attempt uses a fresh connection so a failed metadata query does not
    # leave the next fallback in an aborted transaction.
    try:
        with engine.connect() as connection:
            names = inspect(connection).get_pk_constraint(table, schema=schema).get("constrained_columns") or []
        if names:
            return list(names)
    except (DBAPIError, NotImplementedError) as exc:
        if not metadata_unavailable(exc):
            raise RuntimeError("Primary-key metadata read failed") from None
        failed = True
    dialect = engine.dialect.name
    # The parameterized catalog queries preserve composite-key ordinal order.
    try:
        with engine.connect() as connection:
            rows = connection.execute(text(CATALOG_SQL[dialect]), {"schema": schema, "table": table}).fetchall()
        if rows:
            return [row[0] for row in rows]
        # A catalog can hide rows when metadata permissions are absent.
        if dialect != "mysql":
            if failed:
                raise RuntimeError("Cannot confirm absence of PRIMARY KEY after metadata access failure")
            return []
    except DBAPIError as exc:
        if dialect != "mysql" or not metadata_unavailable(exc):
            raise RuntimeError("Primary-key catalog read failed") from None
    quote = engine.dialect.identifier_preparer.quote_identifier
    # MySQL's last fallback reads only PRIMARY and explicitly sorts index columns.
    try:
        with engine.connect() as connection:
            rows = connection.exec_driver_sql(f"SHOW INDEX FROM {quote(schema)}.{quote(table)}").mappings().all()
        return [row["Column_name"] for row in sorted((r for r in rows if r["Key_name"] == "PRIMARY"),
                                                     key=lambda r: int(r["Seq_in_index"]))]
    except DBAPIError:
        raise RuntimeError("Cannot read declared PRIMARY KEY") from None
