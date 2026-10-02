# Configuration guide

English | [简体中文](CONFIGURATION.zh.md) | [README](README.md)

To address practical challenges in foreign key detection, LLM-FK provides detailed configuration parameters for different database schemas, data characteristics, and model services.

## Choosing a configuration

| Scenario | Configuration |
|---|---|
| Detect foreign keys from a supplied prepared dataset | Configure the model in [examples/detect.toml](examples/detect.toml), then select the dataset with `detect --input`. |
| Process your own CSV tables | Start with [examples/csv-metanome.toml](examples/csv-metanome.toml). |
| Process a MySQL database | Start with [examples/database.toml](examples/database.toml). |
| Use reliable declared primary keys | Set `keys.prefer_declared_primary_key = true` in the preprocessing configuration. |
| Reduce a large candidate set when MinUCC discovery is disabled | Consider `rules.target_cardinality_filter = true`; choose the threshold with composite keys in mind. |
| Match related but differently declared column types | Set `rules.type_matching = "compatible"`. |
| Add knowledge about the application's business domain | Set the root-level `database_background` in the detection configuration. |

Preprocessing and detection use separate configurations. Data-source, discovery, key-policy, and filtering settings take effect when generating `prepared.json`. Detection reads the saved candidates, profiles, and key-selection paths; changing preprocessing settings in a detection configuration does not rebuild them. Regenerate the prepared data to change these settings.

The tables below show code defaults when a parameter is omitted. Individual examples may override them. Relative data and JAR paths are resolved against the TOML configuration file. Sections such as `[rules]` and `[llm]` group their parameters; `sources` is an array of tables declared with `[[sources]]`.

## Key selection and discovery

| Parameter | Default | Description |
|---|---|---|
| `keys.prefer_declared_primary_key` | `false` | Use a declared primary key directly when available, skipping MinUCC discovery and model-based key selection for that table. Tables without a declared primary key continue through the configured UCC route. |
| `discovery.ind.method` | `"spider"` | `spider`: SPIDER; `sql`: direct database queries or local CSV set comparisons; `import`: existing IND results; `none`: skip IND filtering. SPIDER and SQL compute exact INDs. |
| `discovery.ucc.method` | `"hyucc"` | `hyucc`: HyUCC; `brute_force`: exact enumeration, suitable for small inputs; `import`: existing MinUCC results; `none`: let Profiler infer the referenced key from the table structure and samples. |
| `discovery.ind.path` | Not set | Existing IND result file, required for IND `import`. |
| `discovery.ucc.path` | Not set | Existing UCC result file, required for UCC `import`. |
| `discovery.table_map` | Not set | Optional JSON mapping of discovery-result table aliases to table identities. |
| `scope.mode` | `"same_database"` | Limit candidates to each source/database, including its schemas. `cross_database` also allows relationships across databases or sources. If specified during detection, the scope must match the prepared input. |

For a relatively simple database with complete, reliable primary-key declarations that reflect the intended reference targets, enabling `prefer_declared_primary_key` reduces discovery and model-selection work. Keep the default MinUCC route when primary keys are missing or other unique keys may be the intended reference targets. CSV sources do not supply declared primary-key metadata.

A single available MinUCC is selected without an LLM request; multiple MinUCCs are passed to Profiler. Disabling UCC discovery selects the schema-inference route, rather than disabling Profiler.

Approximate IND discovery is not a built-in method. Integrating an approximate algorithm requires a discovery adapter and a definition of its violation tolerance. `rules.target_cardinality_min` is not an IND error tolerance.

## Candidate filtering

| Parameter | Default | Description |
|---|---|---|
| `rules.allow_same_table` | `true` | Allow references between different columns of the same table. A column referencing itself is always excluded. |
| `rules.exclude_empty_tables` | `true` | Exclude zero-row tables from candidate generation. |
| `rules.exclude_all_null_columns` | `true` | Exclude all-NULL columns in nonempty tables, independently of empty-table filtering. |
| `rules.type_matching` | `"strict"` | `strict`: equal normalized base types; `compatible`: equal type families; `off`: no type-matching filter. |
| `rules.exclude_unsuitable_types` | `true` | Enable the type exclusion list below. |
| `rules.unsuitable_types` | `["float", "double", "real", "bool", "boolean", "bit", "decimal"]` | Base types to exclude. Adjust this list for the schema. |
| `rules.target_cardinality_filter` | `false` | Filter targets by their distinct-value ratio. |
| `rules.target_cardinality_min` | `0.9` | Minimum distinct non-null target values / total target table rows, in `[0, 1]`. Used only when the cardinality filter is enabled. |
| `rules.target_not_null_filter` | `false` | Exclude target columns containing NULL. |

The cardinality filter can help limit candidates when MinUCC pruning is unavailable or weak. A component of a composite key may contain repeated values, so this filter can also remove valid composite-key components. It does not reject a target by this ratio when its cardinality is unavailable or its table has zero rows.

Allowing empty tables or all-NULL columns does not bypass an enabled IND filter: a nonempty source value set cannot reference an empty target value set. Empty source sets can retain structural candidates when the other rules allow them. Explicit `ind.method = "none"` skips containment checks.

## Models and detection

| Parameter | Default | Description |
|---|---|---|
| `language` | `"zh"` | Prompt language: `zh` or `en`. |
| `database_background` | `""` | Optional business context prepended to every agent's complete prompt. An empty string adds no background section. |
| `verifier.enabled` | `true` | Run conflict resolution. When disabled, export Refiner's positive predictions directly. |
| `llm.model` | Required | Model identifier accepted by the service. |
| `llm.base_url` | `https://api.openai.com/v1` | OpenAI-compatible Chat Completions endpoint. |
| `llm.api_key_env` | `"OPENAI_API_KEY"` | Name of the environment variable containing the API key. |
| `llm.concurrency` | `4` | Maximum concurrent model requests within supported stages; must be at least `1`. |
| `llm.timeout` | `600` | Request timeout in seconds; must be greater than `0`. |
| `llm.max_retries` | `2` | Additional SDK retries for retryable request failures. |
| `llm.parse_retries` | `2` | Additional attempts for unavailable or invalid model decisions. |
| `llm.parameters` | `{}` | Additional model request parameters shared by all agents. |
| `llm.parameters.temperature` | Not set | Optional sampling temperature. Set to `0` for less variable output when supported by the service. |

For example, merge these settings into the corresponding sections of the detection configuration. Root-level settings must precede section headers:

```toml
language = "zh"
database_background = "This database manages university courses, students, and enrollment."

[verifier]
enabled = true

[llm]
model = "YOUR_MODEL_NAME"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
concurrency = 4

[llm.parameters]
temperature = 0
```

Only pass parameters supported by the selected service. Core request fields such as `model`, `messages`, and `stream` cannot be overridden through `llm.parameters`. API keys and database credentials belong in environment variables.

| Stage | Concurrency unit |
|---|---|
| Profiler | Independent target tables |
| Interpreter | Sequential |
| Refiner | Independent candidate column pairs |
| Verifier: multiple references | Independent conflict groups |
| Verifier: cyclic references | Sequential cycle resolution |

Stages run in order. `llm.concurrency` does not control database queries or SPIDER/HyUCC execution. Use a new output directory when changing model settings, prompts, database background, or the Verifier setting; `--resume` continues a run with matching input and configuration.

## Data sources

These settings belong to each `[[sources]]` entry. The implementation has been tested with CSV and MySQL. PostgreSQL, SQL Server, and cross-database support will be further updated.

| Parameter within `sources` | Default | Description |
|---|---|---|
| `name` | Required | Unique, nonempty source identifier. |
| `kind` | `"csv"` | Source adapter: `csv`, `mysql`, `postgres`, or `sqlserver`. |
| `path` | Required for CSV | Directory containing CSV tables with header rows. |
| `tables` | All available tables | Optional table-name list. CSV names exclude the `.csv` extension. |
| `database` | SQL: connection database; CSV: empty | Database identifier used in saved table identities; it does not replace the connection URL. |
| `schema` | SQL: database default; CSV: empty | Schema to read, or a schema identifier for CSV tables. |
| `schemas` | Not set | SQL schema list; a nonempty list takes precedence over `schema`. |
| `encoding` | `"utf-8-sig"` | CSV encoding. |
| `delimiter` | `","` | CSV field separator. |
| `null_values` | `[""]` | CSV strings treated as NULL. Nonempty text such as `NA`, `None`, and `nan` is preserved unless explicitly listed. |
| `types` | `{}` | CSV type declarations indexed by table name and column name. |
| `url_env` | `"LLM_FK_DATABASE_URL"` | Environment variable containing the SQLAlchemy URL used to read SQL metadata and statistics. |
| `jdbc_url_env` | Not set | Environment variable containing the JDBC URL; required for direct SQL input to SPIDER/HyUCC. |
| `jdbc_user_env` / `jdbc_password_env` | Not set | Environment variables supplying JDBC credentials when required. |

CSV type declarations can be added under the corresponding source:

```toml
[[sources]]
name = "shop"
kind = "csv"
path = "tables"

[sources.types.orders]
order_id = "bigint"
order_date = "date"
```

Here `tables/orders.csv` must contain `order_id` and `order_date`. Explicit date and time declarations require supported ISO-formatted values; declaring a type does not parse arbitrary regional date formats. Keep identifiers with meaningful leading zeros as text.

## Java and query resources

Use JDK 21 for the supplied Metanome tools. See [README: Java and Metanome](README.md#java-and-metanome) for setup and citations.

| Parameter | Default | Description |
|---|---|---|
| `discovery.cli_jar` | Not set | Metanome CLI JAR; required for Java discovery. |
| `discovery.spider_jar` | Not set | SPIDER JAR; required when IND discovery uses SPIDER. |
| `discovery.hyucc_jar` | Not set | HyUCC JAR; required when UCC discovery uses HyUCC. |
| `discovery.jdbc_jars` | `[]` | JDBC driver JARs for SQL inputs. CSV-only discovery does not need them. |
| `discovery.java` / `discovery.javac` | `"java"` / `"javac"` | Java executable names or paths. |
| `discovery.java_options` | `["-Xmx4g"]` | JVM options; `-Xmx` sets maximum heap memory, not total process memory. |
| `discovery.timeout` | `0` | General discovery timeout in seconds; `0` means no application deadline. |
| `discovery.ind.timeout` / `discovery.ucc.timeout` | Inherit `discovery.timeout` | Per-algorithm timeout overrides. |
| `discovery.compile_timeout` | `120` | JDBC bridge compilation timeout in seconds. |
| `discovery.temp_directory` | System temporary directory | Parent directory for temporary algorithm files. |
| `discovery.null_marker` | `"__LLM_FK_NULL__"` | NULL marker for generated Metanome CSV input; must not equal a real data value. |
| `sources.connect_timeout` | `120` | Connection timeout in seconds; `0` omits the explicit driver timeout. |
| `sources.query_timeout` | `0` | Python-side database query timeout in seconds; enforcement depends on the database and driver. |
| `sources.jdbc_query_timeout` | Inherit `query_timeout`, otherwise `0` | JDBC query timeout in seconds. |
| `sources.jdbc_fetch_size` | `1000` | JDBC fetch-size hint. |
| `sources.statistics_batch_size` | `16` | Number of columns aggregated per statistics query; reduce for wide or expensive tables. |

Discovery, compilation, and query timeout values of `0` mean no application deadline. This differs from `llm.timeout`, which must be positive. Algorithm timeouts stop the operation rather than returning partial discovery results.
