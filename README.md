# LLM-FK

English | [简体中文](README.zh.md)

Code for **[LLM-FK: Multi-Agent LLM Reasoning for Foreign Key Detection in Large-Scale Complex Databases](https://aclanthology.org/2026.findings-acl.1660/)**.

If you find this work helpful, please [cite our paper](#citation).

## Method

To support practical foreign key reconstruction, LLM-FK separates preprocessing from foreign key detection. Preprocessing collects column profiles, discovers inclusion dependencies (INDs) and minimal unique column combinations (MinUCCs), and computes candidate relationship features. The detection pipeline consists of four agents:

1. **Profiler — Unique-Key-Driven Schema Decomposition**: decomposes FK detection into directed candidate column-pair validation tasks. It selects the most plausible referenced unique key from each target table's MinUCCs and prunes pairs whose target columns do not belong to the selected key.
2. **Interpreter — Self-Augmented Domain Knowledge Injection**: analyzes the table names involved in the candidate set to infer the application domain and relevant entity knowledge, providing shared semantic context for the Refiner and Verifier.
3. **Refiner — Multi-Perspective CoT Reasoning**: combines domain knowledge with compact structural representations of schema definitions, statistical metadata, inter-column dependencies, and sample data. It evaluates each candidate FK from syntactic, statistical, and semantic perspectives.
4. **Verifier — Holistic Conflict Resolution**: aggregates local FK predictions into a schema topology graph and resolves multiple-reference and cyclic-reference conflicts. It first selects among competing targets, then iteratively removes the least plausible reference from the shortest cycle to obtain a globally consistent FK set.

The implementation has been tested with **MySQL and CSV files**. Support for **PostgreSQL, SQL Server, cross-database foreign key detection, and a frontend visualization interface** will be further updated.

## Installation

Use Python **3.10 or later**. Run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python run.py --help
```

Java is only required when running SPIDER/HyUCC during preprocessing. Detection from the supplied prepared datasets requires neither Java nor a database connection.

## Model configuration

Edit [examples/detect.toml](examples/detect.toml) to set `llm.model`, `llm.base_url`, and `llm.api_key_env` for an OpenAI-compatible Chat Completions endpoint. The API key is read from the named environment variable.

PowerShell:

```powershell
$env:OPENAI_API_KEY = "YOUR_API_KEY"
```

Bash:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

Prompts default to **Chinese**. Set the root-level `language = "en"` to use the corresponding English prompts. Both catalogs are in [src/llm_fk/prompts](src/llm_fk/prompts).

The annotated configuration also provides:

- `database_background`: optional database context, prepended to all agent prompts; empty by default.
- `verifier.enabled`: enables conflict resolution; `true` by default.
- `llm.concurrency`: maximum simultaneous model requests; `4` by default. Profiler tables, Refiner pairs, and independent Verifier multiple-reference groups run concurrently. Interpreter and cycle resolution run sequentially.
- `[llm.parameters]`: shared request parameters for every agent. For example, uncomment this section and `temperature = 0` to set temperature for all model calls.

## Run with the prepared datasets

We provide **preprocessed results for the five datasets used in the paper**. Each dataset directory contains `prepared.json` and `ground_truth.csv`. The ground-truth file lists only true foreign-key relationships using four columns: `Table_A`, `Column_A`, `Table_B`, and `Column_B` (source → target). It is used for evaluation only.

| Dataset | Directory | Preprocessing candidates |
|---|---|---:|
| Northwind | `datasets/northwind` | 109 |
| TPC-H | `datasets/tpch` | 84 |
| TPC-E | `datasets/tpce` | 321 |
| AdventureWorks | `datasets/adventureworks` | 3,753 |
| MusicBrainz | `datasets/musicbrainz` | 53,101 |

After configuring the model, run any dataset independently:

```bash
python run.py detect --input datasets/northwind --config examples/detect.toml --output runs/northwind
python run.py detect --input datasets/tpch --config examples/detect.toml --output runs/tpch
python run.py detect --input datasets/tpce --config examples/detect.toml --output runs/tpce
python run.py detect --input datasets/adventureworks --config examples/detect.toml --output runs/adventureworks
python run.py detect --input datasets/musicbrainz --config examples/detect.toml --output runs/musicbrainz
```

Each command executes all four agents. All five datasets share `examples/detect.toml`; configure the model once and select the dataset with `--input`.

To resume an interrupted run with the same input and configuration:

```bash
python run.py detect --input datasets/northwind --config examples/detect.toml --output runs/northwind --resume
```

Sample tables in prompts show at most five rows, with each value limited to its first 25 characters. Textual range values longer than 256 characters are also abbreviated. Truncated values are marked explicitly; stored data and statistical calculations retain the complete values.

Missing model choices, missing content, and refusals are retried using `llm.parse_retries` (default: two retries, three attempts in total). If every attempt is unavailable, Profiler proceeds with an empty key selection; other agents still fail. Explicit Profiler abstentions are accepted immediately. Transport failures, malformed decisions, and truncated output are not converted to an empty key.

Use a new output directory when changing the model settings, prompts, or input.

### Results and evaluation

The main output is `runs/<dataset>/foreign_keys.csv`, containing directed relationships with columns `Table_A`, `Column_A`, `Table_B`, and `Column_B` (source → target). `result.json` contains structured results and token usage. `candidates.csv` contains the candidates retained by Profiler. Stage outputs and checkpoints are saved in the same run directory.

Evaluate each dataset with:

```bash
python run.py evaluate --predictions runs/northwind/foreign_keys.csv --truth datasets/northwind/ground_truth.csv
python run.py evaluate --predictions runs/tpch/foreign_keys.csv --truth datasets/tpch/ground_truth.csv
python run.py evaluate --predictions runs/tpce/foreign_keys.csv --truth datasets/tpce/ground_truth.csv
python run.py evaluate --predictions runs/adventureworks/foreign_keys.csv --truth datasets/adventureworks/ground_truth.csv
python run.py evaluate --predictions runs/musicbrainz/foreign_keys.csv --truth datasets/musicbrainz/ground_truth.csv
```

Evaluation automatically reads `candidates.csv` from the same directory as the prediction CSV and reports precision, recall, F1, and error counts within that Profiler candidate set. A missing candidate file causes an error. Predictions outside the candidate set are rejected. It also reports:

- `profiler_candidate_count`: number of distinct candidates retained by Profiler.
- `pruned_true_foreign_keys`: number of provided true foreign keys absent from that candidate set.

Pruned true foreign keys are counted separately from `false_negatives`, which counts missed true foreign keys within the evaluated candidate set.

Recall uses the provided true foreign keys retained in the Profiler candidate set as its denominator. True foreign keys excluded by Profiler are reported separately in `pruned_true_foreign_keys`.

## Preprocess your own data

Preprocessing does not call an LLM. The resulting directory can be passed directly to `detect --input`.

### Java and Metanome

Preprocessing uses **[Metanome](https://github.com/HPI-Information-Systems/Metanome)** with SPIDER for IND discovery and HyUCC for MinUCC discovery. The required JARs are included in [external](external). Please also cite Metanome and the relevant discovery algorithms when using them; see the official [Metanome project](https://github.com/HPI-Information-Systems/Metanome) and [algorithm repository](https://github.com/HPI-Information-Systems/metanome-algorithms).

Use **JDK 21**, with `java` and `javac` available on `PATH`:

```bash
java -version
javac -version
```

Alternatively, set `java` and `javac` executable paths inside the configuration's `[discovery]` section. File paths in configuration files are resolved relative to the TOML file. Adjust `java_options` to set the available JVM heap.

### CSV

[examples/csv-metanome.toml](examples/csv-metanome.toml) runs SPIDER and HyUCC on the included school example:

```bash
python run.py preprocess --config examples/csv-metanome.toml --output artifacts/school
python run.py detect --input artifacts/school --config examples/detect.toml --output runs/school
```

For your own data, change `sources.path` to a directory containing CSV tables with header rows. Empty fields are NULL by default; nonempty strings such as `NA`, `None`, and `nan` remain text. Configure `null_values` when your data uses other NULL markers.

[examples/prepare.toml](examples/prepare.toml) demonstrates importing existing IND/MinUCC results for the school example without Java:

```bash
python run.py preprocess --config examples/prepare.toml --output artifacts/school-import
```

### MySQL

Edit [examples/database.toml](examples/database.toml), including its table list, for your database. Set the connection variables below; URL-encode special characters in the SQLAlchemy URL's username and password.

```powershell
$env:LLM_FK_DATABASE_URL = "mysql+pymysql://USER:PASSWORD@127.0.0.1:3306/DATABASE"
$env:LLM_FK_JDBC_URL = "jdbc:mysql://127.0.0.1:3306/DATABASE"
$env:LLM_FK_JDBC_USER = "USER"
$env:LLM_FK_JDBC_PASSWORD = "PASSWORD"
python run.py preprocess --config examples/database.toml --output artifacts/mysql
python run.py detect --input artifacts/mysql --config examples/detect.toml --output runs/mysql
```

In Bash, use `export NAME="VALUE"` for these variables. The SQLAlchemy connection reads metadata and statistics; the JDBC connection is used by Metanome. Examples for Northwind and AdventureWorks are also provided.

Additional annotated examples cover declared primary keys, empty-table handling, type filtering, disabled IND/UCC discovery, and relationship scope. The standard discovery methods are `spider` and `hyucc`.

## Repository layout

```text
src/llm_fk/       Preprocessing, four agents, prompts, and evaluation
examples/        Annotated configurations and small CSV examples
datasets/        Prepared datasets and ground-truth foreign keys
external/        Metanome, algorithm, and JDBC JARs
requirements.txt Python dependencies
run.py           Command-line entry point
```

## License

The LLM-FK source code is licensed under the [Apache License 2.0](LICENSE). Third-party software and datasets retain their respective licenses; see [external](external/README.md) for third-party software notices.

## Citation

```bibtex
@inproceedings{tang2026llm,
  title={LLM-FK: Multi-Agent LLM Reasoning for Foreign Key Detection in Large-Scale Complex Databases},
  author={Tang, Zijian and Zhang, Ying and Cai, Sibo and Wang, Ruoxuan},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={33201--33228},
  year={2026}
}
```
