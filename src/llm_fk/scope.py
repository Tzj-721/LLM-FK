"""Relationship scope is independent of SQL connection reachability."""
import json


def database_key(table):
    return json.dumps([table.source, table.database], ensure_ascii=False)


def validate_scope(mode):
    if mode not in {"same_database", "cross_database"}:
        raise ValueError("scope.mode must be same_database or cross_database")
    return mode


def in_scope(pair, mode):
    return mode == "cross_database" or database_key(pair.source.table) == database_key(pair.target.table)


def knowledge_for(knowledge, table):
    return knowledge[database_key(table)] if isinstance(knowledge, dict) else knowledge
