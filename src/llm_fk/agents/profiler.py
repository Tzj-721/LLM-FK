from concurrent.futures import ThreadPoolExecutor
from .parsing import select_key, infer_key


class Profiler:
    def run(self, prepared, prompts, context):
        def select(table_id):
            table = prepared.table(table_id)
            path = prepared.key_paths[table_id.key]
            if path == "declared_primary_key":
                return list(table.declared_primary_key), "declared_primary_key"
            if path == "schema":
                key = context.ask("profiler", prompts.profiler_schema(table, prepared.ucc_status[table_id.key]),
                                  lambda text: infer_key(text, [c.name for c in table.columns]))
                return key, "schema_inferred"
            keys = prepared.min_uccs[table_id.key]
            if not keys:
                return [], "min_ucc"
            if len(keys) == 1:
                index = 0
            else:
                index = context.ask("profiler", prompts.profiler(table, keys), lambda text: select_key(text, len(keys)))
            return keys[index] if index is not None else [], "min_ucc"

        table_ids = sorted({p.target.table for p in prepared.candidates})
        # Workers select keys independently; publish results in stable table order.
        with ThreadPoolExecutor(max_workers=context.config.concurrency) as pool:
            decisions = list(pool.map(select, table_ids))
        chosen, evidence = {}, {}
        for table_id, (key, source) in zip(table_ids, decisions):
            chosen[table_id.key], evidence[table_id.key] = key, source
        candidates = [p for p in prepared.candidates if p.target.column in chosen[p.target.table.key]]
        context.stage("profiler", {"selected_keys": chosen, "key_evidence": evidence, "candidates": [p.to_dict() for p in candidates]})
        return candidates
