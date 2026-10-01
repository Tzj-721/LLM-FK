# LLM-FK

[English](README.md) | 简体中文

论文 **[LLM-FK: Multi-Agent LLM Reasoning for Foreign Key Detection in Large-Scale Complex Databases](https://aclanthology.org/2026.findings-acl.1660/)** 的代码实现。

如果你觉得这项工作有帮助，请[引用我们的论文](#引用)。

## 方法概述

为了方便实际外键重建的使用，LLM-FK 将预处理与外键检测分离。预处理收集列画像，发现包含依赖（IND）和最小唯一列组合（MinUCC），计算候选关系特征。外键检测流程由四个 Agent 组成：

1. **Profiler — 唯一键驱动的模式分解**：将外键检测分解为有向候选列对的验证任务。从每个目标表的 MinUCC 中选择最可能被引用的唯一键，并剪除目标列不属于所选唯一键的候选列对。
2. **Interpreter — 自增强领域知识注入**：分析候选集涉及的表名，推断数据库的应用领域和相关实体知识，为 Refiner 和 Verifier 提供共享的语义上下文。
3. **Refiner — 多视角 CoT 推理**：将领域知识与模式定义、统计元数据、列间依赖和样本数据的紧凑结构表示相结合，从语法、统计和语义三个视角判断每个候选外键。
4. **Verifier — 整体冲突消解**：将局部外键预测汇总为模式拓扑图，消解多引用和循环引用冲突。先在竞争目标中选择最合理的引用，再迭代移除最短环中最不合理的引用，得到全局一致的外键集合。

当前实现已经在 **MySQL 和 CSV 文件**上测试，**PostgreSQL、SQL Server、跨库外键检测和前端可视化**的支持将在后续进一步更新。

## 安装

需要 Python **3.10 或更高版本**。在仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python run.py --help
```

只有预处理阶段运行 SPIDER/HyUCC 时需要 Java。直接使用提供的预处理数据进行检测，不需要 Java 或数据库连接。

## 模型配置

编辑 [examples/detect.toml](examples/detect.toml)，设置 `llm.model`、`llm.base_url` 和 `llm.api_key_env`，使用兼容 OpenAI Chat Completions 的接口。API Key 从配置指定的环境变量读取。

PowerShell：

```powershell
$env:OPENAI_API_KEY = "YOUR_API_KEY"
```

Bash：

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

提示词默认使用**中文**。将根级配置改为 `language = "en"` 可切换为对应的英文提示词。两份提示词位于 [src/llm_fk/prompts](src/llm_fk/prompts)。

配置文件含详细英文注释，还可设置：

- `database_background`：添加到所有 Agent 提示词前的数据库背景信息，默认为空。
- `verifier.enabled`：是否启用冲突消解，默认为 `true`。
- `llm.concurrency`：模型请求的最大并发数，默认为 `4`。Profiler 按目标表、Refiner 按列对、Verifier 按独立多引用冲突组并行；Interpreter 和循环引用冲突消解串行执行。
- `[llm.parameters]`：所有 Agent 共用的请求参数。例如取消该节及 `temperature = 0` 的注释，即可统一设置温度。

## 使用预处理数据复现

为了便于复现，提供**论文采用的五套数据集的预处理结果**。每个数据集目录包含 `prepared.json` 和 `ground_truth.csv`。后者仅列出真实外键关系，采用 `Table_A`、`Column_A`、`Table_B`、`Column_B` 四列（源列 → 目标列），仅用于评估。

| 数据集 | 目录 | 预处理候选数量 |
|---|---|---:|
| Northwind | `datasets/northwind` | 109 |
| TPC-H | `datasets/tpch` | 84 |
| TPC-E | `datasets/tpce` | 321 |
| AdventureWorks | `datasets/adventureworks` | 3,753 |
| MusicBrainz | `datasets/musicbrainz` | 53,101 |

完成模型配置后，可分别运行：

```bash
python run.py detect --input datasets/northwind --config examples/detect.toml --output runs/northwind
python run.py detect --input datasets/tpch --config examples/detect.toml --output runs/tpch
python run.py detect --input datasets/tpce --config examples/detect.toml --output runs/tpce
python run.py detect --input datasets/adventureworks --config examples/detect.toml --output runs/adventureworks
python run.py detect --input datasets/musicbrainz --config examples/detect.toml --output runs/musicbrainz
```

每条命令完整执行四个 Agent。五套数据统一使用 `examples/detect.toml`，只需配置一次模型，通过 `--input` 选择数据集。

使用相同输入和配置恢复中断的运行：

```bash
python run.py detect --input datasets/northwind --config examples/detect.toml --output runs/northwind --resume
```

修改模型设置、提示词或输入后，请使用新的输出目录。

### 结果与评估

主要输出为 `runs/<dataset>/foreign_keys.csv`，包含 `Table_A`、`Column_A`、`Table_B`、`Column_B` 四列，方向为源列 → 目标列。`result.json` 保存结构化结果和 token 用量，`candidates.csv` 保存 Profiler 剪枝后的候选。各阶段输出和断点记录保存在同一运行目录。

分别评估：

```bash
python run.py evaluate --predictions runs/northwind/foreign_keys.csv --truth datasets/northwind/ground_truth.csv --candidates runs/northwind/candidates.csv
python run.py evaluate --predictions runs/tpch/foreign_keys.csv --truth datasets/tpch/ground_truth.csv --candidates runs/tpch/candidates.csv
python run.py evaluate --predictions runs/tpce/foreign_keys.csv --truth datasets/tpce/ground_truth.csv --candidates runs/tpce/candidates.csv
python run.py evaluate --predictions runs/adventureworks/foreign_keys.csv --truth datasets/adventureworks/ground_truth.csv --candidates runs/adventureworks/candidates.csv
python run.py evaluate --predictions runs/musicbrainz/foreign_keys.csv --truth datasets/musicbrainz/ground_truth.csv --candidates runs/musicbrainz/candidates.csv
```

这些命令在提供的 Profiler 候选范围内计算精确率、召回率、F1 和错误数量，同时输出：

- `profiler_candidate_count`：Profiler 剪枝后保留的不同候选数量。
- `pruned_true_foreign_keys`：提供的真实外键中，不在该候选集合中的数量。

被剪掉的真实外键与 `false_negatives` 分开计数；后者表示评估候选范围内漏检的真实外键。为保持兼容，`ground_truth_outside_candidates` 仍提供相同的剪枝计数。

省略 `--candidates` 时，按全部提供的真实外键评估，包括被 Profiler 排除的外键。此时未提供 Profiler 候选集合，`profiler_candidate_count` 和 `pruned_true_foreign_keys` 均为 `null`。

## 预处理自己的数据

预处理不调用大模型。生成的目录可直接作为 `detect --input` 的输入。

### Java 与 Metanome

预处理使用 **[Metanome](https://github.com/HPI-Information-Systems/Metanome)**，通过 SPIDER 发现 IND，通过 HyUCC 发现 MinUCC。所需 JAR 已放在 [external](external) 中。使用这些工具时，请同时引用 Metanome 和相应发现算法的工作，参见 [Metanome 官方项目](https://github.com/HPI-Information-Systems/Metanome)及[算法仓库](https://github.com/HPI-Information-Systems/metanome-algorithms)。

使用 **JDK 21**，确保 `java` 和 `javac` 已加入 `PATH`：

```bash
java -version
javac -version
```

也可在配置的 `[discovery]` 节指定 `java`、`javac` 的可执行文件路径。配置中的文件路径相对于 TOML 文件解析，`java_options` 可用于设置 JVM 堆内存。

### CSV

[examples/csv-metanome.toml](examples/csv-metanome.toml) 使用 SPIDER 和 HyUCC 处理附带的 school 示例：

```bash
python run.py preprocess --config examples/csv-metanome.toml --output artifacts/school
python run.py detect --input artifacts/school --config examples/detect.toml --output runs/school
```

使用自己的数据时，将 `sources.path` 改为包含 CSV 表格文件的目录，每个文件应包含表头。默认将空字段视为 NULL；`NA`、`None`、`nan` 等非空字符串保留为文本。数据采用其他 NULL 标记时，可配置 `null_values`。

[examples/prepare.toml](examples/prepare.toml) 演示为 school 示例导入已有 IND/MinUCC 结果，无需 Java：

```bash
python run.py preprocess --config examples/prepare.toml --output artifacts/school-import
```

### MySQL

根据数据库修改 [examples/database.toml](examples/database.toml)，包括表名列表。设置以下连接环境变量；SQLAlchemy URL 中用户名、密码的特殊字符需要进行 URL 编码。

```powershell
$env:LLM_FK_DATABASE_URL = "mysql+pymysql://USER:PASSWORD@127.0.0.1:3306/DATABASE"
$env:LLM_FK_JDBC_URL = "jdbc:mysql://127.0.0.1:3306/DATABASE"
$env:LLM_FK_JDBC_USER = "USER"
$env:LLM_FK_JDBC_PASSWORD = "PASSWORD"
python run.py preprocess --config examples/database.toml --output artifacts/mysql
python run.py detect --input artifacts/mysql --config examples/detect.toml --output runs/mysql
```

Bash 中使用 `export NAME="VALUE"` 设置上述变量。SQLAlchemy 连接用于读取元数据和统计，JDBC 连接供 Metanome 使用。仓库也提供 Northwind 和 AdventureWorks 配置示例。

其他带注释的配置示例涵盖声明主键、空表处理、类型过滤、关闭 IND/UCC 发现和关系范围。标准发现算法为 `spider` 和 `hyucc`。

## 仓库结构

```text
src/llm_fk/       预处理、四个 Agent、提示词与评估
examples/        配置及小型 CSV 示例
datasets/        预处理数据与真实外键
external/        Metanome、算法及 JDBC JAR
requirements.txt Python 依赖
run.py           命令行入口
```

## 许可证

Copyright 2026 Zijian Tang, Ying Zhang, Sibo Cai, and Ruoxuan Wang.

LLM-FK 自身代码采用 [Apache-2.0 许可证](LICENSE)。第三方软件和数据集保留各自的许可证；第三方软件许可说明见 [external](external/README.md)。

## 引用

```bibtex
@inproceedings{tang2026llm,
  title={LLM-FK: Multi-Agent LLM Reasoning for Foreign Key Detection in Large-Scale Complex Databases},
  author={Tang, Zijian and Zhang, Ying and Cai, Sibo and Wang, Ruoxuan},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={33201--33228},
  year={2026}
}
```
