"""Language catalogs and rendering with optional user-provided database background."""
from collections import Counter
from importlib.resources import files
import json
from string import Template
from ..io import digest
from ..scope import database_key, knowledge_for


SAMPLE_ROWS = 5
SAMPLE_VALUE_CHARS = 25
STAT_VALUE_CHARS = 256


def display(value):
    return "N/A" if value is None else str(value)


def identifier(value):
    return value if value.isidentifier() else '"' + value.replace('"', '""') + '"'


class Prompts:
    def __init__(self, prepared, language="zh", database_background=""):
        if language not in {"zh", "en"}:
            raise ValueError("language must be zh or en")
        if not isinstance(database_background, str):
            raise ValueError("database_background must be a string")
        self.prepared = prepared
        self.language = language
        self.database_background = database_background
        self.catalog = json.loads(files(__package__).joinpath(language + ".json").read_text(encoding="utf-8"))
        counts = Counter((database_key(t.identity), t.identity.table) for t in prepared.tables)
        quote = lambda value: '"' + value.replace('"', '""') + '"'
        self.table_names = {}
        for t in prepared.tables:
            identity = t.identity
            if prepared.scope == "cross_database":
                label = json.dumps([identity.source, identity.database, identity.schema, identity.table], ensure_ascii=False)
            elif counts[database_key(identity), identity.table] > 1:
                label = quote(identity.schema) + "." + quote(identity.table)
            else:
                label = identifier(identity.table)
            self.table_names[identity] = label
        labels = [(database_key(t.identity), self.column_label_raw(t.identity, c.name)) for t in prepared.tables for c in t.columns]
        self.ambiguous_labels = {label for label, count in Counter(labels).items() if count > 1}

    @property
    def fingerprint(self):
        return digest({"catalog": self.catalog, "database_background": self.database_background,
                       "presentation": {"sample_rows": SAMPLE_ROWS, "sample_value_chars": SAMPLE_VALUE_CHARS,
                                        "stat_value_chars": STAT_VALUE_CHARS}})

    def render(self, name, **values):
        prompt = Template(self.catalog[name]).substitute({k: display(v) for k, v in values.items()})
        # Prefix complete user prompts only; nested fragments must not repeat the background.
        if self.database_background and name in {"profiler", "profiler_schema", "interpreter", "refiner", "multi", "cycle"}:
            heading = "数据库背景信息" if self.language == "zh" else "Database background"
            return f"{heading}:\n{self.database_background}\n\n{prompt}"
        return prompt

    def table_name(self, identity):
        return self.table_names[identity]

    def export_table_name(self, identity):
        label = self.table_name(identity)
        if list(self.table_names.values()).count(label) > 1:
            return json.dumps([identity.source, identity.database, identity.schema, identity.table], ensure_ascii=False)
        if self.prepared.scope == "same_database" and sum(t.identity.table == identity.table for t in self.prepared.tables) == 1:
            return identity.table
        return label

    def column_label_raw(self, table, column):
        return f"{self.table_name(table)}.{identifier(column)}"

    def column_name(self, col):
        label = self.column_label_raw(col.table, col.column)
        if self.prepared.scope == "cross_database" or (database_key(col.table), label) in self.ambiguous_labels:
            return json.dumps([col.table.source, col.table.database, col.table.schema, col.table.table, col.column], ensure_ascii=False)
        return label

    def edge_name(self, pair):
        return f"{self.column_name(pair.source)} → {self.column_name(pair.target)}"

    def shortened_value(self, value, limit):
        # Bound presentation only; never mutate samples or statistical evidence.
        text = str(value)
        if len(text) <= limit:
            return value
        marker = "已截断" if self.language == "zh" else "truncated"
        return text[:limit] + f"... [{marker}]"

    def sample(self, table, *, index=True, wrap=True):
        import pandas as pd
        rows = [[self.shortened_value(value, SAMPLE_VALUE_CHARS) for value in row]
                for row in table.sample[:SAMPLE_ROWS]]
        frame = pd.DataFrame(rows, columns=[c.name for c in table.columns])
        # Preserve literal sample values (e.g. leading-zero identifiers) during formatting.
        markdown = frame.to_markdown(index=index, disable_numparse=True)
        return "\n```markdown\n" + markdown + "\n```" if wrap else markdown

    def column_values(self, col):
        table = self.prepared.table(col.table)
        item = table.column(col.column)
        return dict(table=self.table_name(col.table), column=col.column, position=item.position,
                    type=item.native_type, length=item.avg_length, cardinality=item.cardinality,
                    rows=table.rows, ratio=round(item.cardinality / table.rows, 2) if table.rows and item.cardinality is not None else None,
                    minimum=self.shortened_value(item.minimum, STAT_VALUE_CHARS),
                    maximum=self.shortened_value(item.maximum, STAT_VALUE_CHARS), sample=self.sample(table))

    def column_info(self, col):
        return self.render("column", **self.column_values(col))

    def pair_values(self, pair, *, percentages=True):
        result = {}
        for suffix, col in [("a", pair.source), ("b", pair.target)]:
            data = self.column_values(col)
            for key, value in data.items():
                target = {"minimum": "min", "maximum": "max"}.get(key, key)
                result[target + "_" + suffix] = value
        features = self.prepared.pair_features[pair.key]
        result.update(features)
        result["source_label"] = self.column_name(pair.source)
        result["target_label"] = self.column_name(pair.target)
        result["ind_status"] = self.ind_status([pair])
        if percentages:
            for name in ("coverage", "out_of_range"):
                result[name] = f"{features[name]:.2%}" if features[name] is not None else "N/A"
            a, b = result["rows_a"], result["rows_b"]
            result["table_ratio"] = f"{a}/{b} = {a / b:.2f}" if b else "N/A"
        return result

    def ind_status(self, pairs):
        verified = all(self.prepared.evidence.get(p.key) in {"verified", "imported"} for p in pairs)
        if self.language == "zh":
            return "已满足包含依赖：源列的非空取值集合是目标列的非空取值集合的子集" if verified else "尚未验证包含依赖；缺失数据不构成包含依赖成立的证据"
        return "inclusion dependency is satisfied: the non-null value set of the source column is a subset of that of the target column" if verified else "Inclusion dependency has not been verified; missing data does not establish that it holds."

    def profiler_schema(self, table, reason):
        return self.render("profiler_schema", table=self.table_name(table.identity), reason=reason,
            sample=self.sample(table, index=False))

    def profiler(self, table, keys):
        base = self.render("profiler_base", table=self.table_name(table.identity))
        sample = self.catalog["profiler_sample_prefix"] + self.sample(table, index=False, wrap=False) + self.catalog["profiler_sample_suffix"]
        options = "\n".join(f"{i}. {','.join(key)}" for i, key in enumerate(keys, 1))
        return self.render("profiler", base=base, sample=sample, principles=self.catalog["profiler_principles"], options=options)

    def interpreter(self, pairs):
        tables = sorted({c.table for pair in pairs for c in (pair.source, pair.target)})
        listing = "\n".join("- " + self.table_name(t) for t in tables)
        if self.prepared.scope == "same_database" and len({database_key(t.identity) for t in self.prepared.tables}) > 1 and tables:
            listing = ("数据库：" if self.language == "zh" else "Database: ") + database_key(tables[0]) + "\n" + listing
        return self.render("interpreter", tables=listing)

    def refiner(self, pair, domain):
        return self.render("refiner", **self.pair_values(pair), domain=knowledge_for(domain, pair.source.table))

    def multi(self, pairs, domain):
        source = pairs[0].source
        targets, stats = [], []
        for i, pair in enumerate(pairs, 1):
            targets.append(self.render("multi_target", i=i, target_label=self.column_name(pair.target),
                                       info=self.column_info(pair.target)))
            stats.append(self.render("multi_stats", i=i, **self.pair_values(pair, percentages=True)))
        return self.render("multi", domain=knowledge_for(domain, source.table), source_label=self.column_name(source),
                           options="\n".join(f"{i}. {self.column_name(p.target)}" for i, p in enumerate(pairs, 1)),
                           source_info=self.column_info(source), target_info="\n\n".join(targets), stats="\n\n".join(stats))

    def cycle(self, pairs, domain):
        columns, seen, stats = [], set(), []
        for i, pair in enumerate(pairs, 1):
            names = dict(i=i, source=self.column_name(pair.source), target=self.column_name(pair.target))
            for col in (pair.source, pair.target):
                if col not in seen:
                    seen.add(col)
                    columns.append(self.render("cycle_column", column=self.column_name(col), info=self.column_info(col)))
            stats.append(self.render("cycle_stats", **names, **self.pair_values(pair, percentages=True)))
        return self.render("cycle", domain=knowledge_for(domain, pairs[0].source.table), path="\n".join(self.edge_name(p) for p in pairs),
                           columns="\n\n".join(columns), stats="\n\n".join(stats))
