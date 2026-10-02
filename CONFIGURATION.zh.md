# 参数配置说明

[English](CONFIGURATION.md) | 简体中文 | [README](README.zh.md)

为了应对实际外键检测中的一些问题，LLM-FK 提供了详细的配置参数，以支持不同数据库结构、数据特征和模型服务等场景。

## 按场景选择配置

| 场景 | 配置方式 |
|---|---|
| 使用提供的预处理数据检测外键 | 在 [examples/detect.toml](examples/detect.toml) 中配置模型，通过 `detect --input` 选择数据集。 |
| 处理自己的 CSV 表格 | 从 [examples/csv-metanome.toml](examples/csv-metanome.toml) 开始配置。 |
| 处理 MySQL 数据库 | 从 [examples/database.toml](examples/database.toml) 开始配置。 |
| 利用可靠的声明主键 | 在预处理配置中设置 `keys.prefer_declared_primary_key = true`。 |
| 关闭 MinUCC 发现后候选过多 | 可以考虑开启 `rules.target_cardinality_filter = true`，并结合联合键情况选择阈值。 |
| 匹配相关但声明类型不同的列 | 设置 `rules.type_matching = "compatible"`。 |
| 补充应用领域知识 | 在检测配置根级设置 `database_background`。 |

预处理与检测分别使用配置。数据源、发现算法、选键策略和过滤规则在生成 `prepared.json` 时生效。检测阶段读取已保存的候选、画像和选键路径；在检测配置中更改预处理参数不会重新生成这些内容。需要调整时，应重新生成预处理数据。

以下表格列出未填写参数时的代码默认值，具体示例可能覆盖这些默认值。相对数据路径和 JAR 路径以 TOML 配置文件所在目录为基准。`[rules]`、`[llm]` 等节用于组织对应参数；`sources` 使用 `[[sources]]` 声明，可配置多个数据源。

## 键选择与候选发现

| 参数 | 默认值 | 说明 |
|---|---|---|
| `keys.prefer_declared_primary_key` | `false` | 存在声明主键时直接使用，跳过该表的 MinUCC 发现和模型选键；没有声明主键的表仍进入配置的 UCC 流程。 |
| `discovery.ind.method` | `"spider"` | `spider`：SPIDER；`sql`：数据库直接查询或 CSV 本地集合比较；`import`：已有 IND 结果；`none`：关闭 IND 过滤。SPIDER 和 SQL 计算严格 IND。 |
| `discovery.ucc.method` | `"hyucc"` | `hyucc`：HyUCC；`brute_force`：精确枚举，适合小型输入；`import`：已有 MinUCC 结果；`none`：由 Profiler 根据表结构和样本推断被引用键。 |
| `discovery.ind.path` | 未设置 | IND `import` 模式必填，指定已有 IND 结果文件。 |
| `discovery.ucc.path` | 未设置 | UCC `import` 模式必填，指定已有 UCC 结果文件。 |
| `discovery.table_map` | 未设置 | 可选 JSON 文件，将发现结果中的表别名映射到表标识。 |
| `scope.mode` | `"same_database"` | 仅生成各数据源、数据库内部的候选，允许跨 schema。`cross_database` 也允许跨数据库或数据源的关系。检测时若指定该参数，必须与预处理输入一致。 |

对于结构较简单、声明主键完整可靠且符合预期引用关系的数据库，开启 `prefer_declared_primary_key` 可以减少发现和模型选键的开销。主键缺失或其他唯一键可能成为引用目标时，建议保留默认 MinUCC 流程。CSV 数据源不提供声明主键元数据。

只有一个可用 MinUCC 时，直接选择而不请求模型；存在多个 MinUCC 时，交给 Profiler 选择。关闭 UCC 发现会进入结构推断路径，并非关闭 Profiler。

近似 IND 目前不是内置选项。接入近似算法需要增加发现算法适配，并定义违反包含依赖的容忍度。`rules.target_cardinality_min` 不是 IND 误差阈值。

## 候选过滤

| 参数 | 默认值 | 说明 |
|---|---|---|
| `rules.allow_same_table` | `true` | 允许同表不同列之间的引用；列引用自身始终排除。 |
| `rules.exclude_empty_tables` | `true` | 从候选生成中排除零行表。 |
| `rules.exclude_all_null_columns` | `true` | 排除非空表中的全 NULL 列，与空表过滤独立控制。 |
| `rules.type_matching` | `"strict"` | `strict`：规范化后的基础类型相同；`compatible`：类型类别相同；`off`：关闭类型匹配过滤。 |
| `rules.exclude_unsuitable_types` | `true` | 启用下面的类型排除列表。 |
| `rules.unsuitable_types` | `["float", "double", "real", "bool", "boolean", "bit", "decimal"]` | 排除的基础类型列表，可按数据库结构调整。 |
| `rules.target_cardinality_filter` | `false` | 是否按目标列不同值比例过滤。 |
| `rules.target_cardinality_min` | `0.9` | 非空不同目标值数／目标表总行数的最低比例，取值 `[0, 1]`；仅在基数比过滤开启时生效。 |
| `rules.target_not_null_filter` | `false` | 排除包含 NULL 的目标列。 |

当 MinUCC 剪枝不可用或效果较弱时，基数比过滤可以帮助控制候选数量。但联合键的单个组成列可能存在重复，因此该过滤也可能排除有效联合键组成列。目标列基数不可用或目标表为零行时，不通过该比率排除目标列。

允许空表或全 NULL 列，不会绕过已启用的 IND 过滤：非空源值集合不能依赖于空目标值集合。源值集合为空时，在其他规则允许的情况下可保留结构候选。显式设置 `ind.method = "none"` 则不检查包含关系。

## 模型与检测流程

| 参数 | 默认值 | 说明 |
|---|---|---|
| `language` | `"zh"` | 提示词语言，可选 `zh` 或 `en`。 |
| `database_background` | `""` | 可选业务背景，添加到各 Agent 完整提示词的前面；空字符串不添加背景信息段落。 |
| `verifier.enabled` | `true` | 是否执行冲突消解；关闭时直接导出 Refiner 判为外键的关系。 |
| `llm.model` | 必填 | 模型服务支持的模型标识。 |
| `llm.base_url` | `https://api.openai.com/v1` | 兼容 OpenAI Chat Completions 的接口地址。 |
| `llm.api_key_env` | `"OPENAI_API_KEY"` | 保存 API Key 的环境变量名称。 |
| `llm.concurrency` | `4` | 支持并发的阶段内，模型请求的最大并发数，至少为 `1`。 |
| `llm.timeout` | `600` | 模型请求超时，单位秒，必须大于 `0`。 |
| `llm.max_retries` | `2` | SDK 对可重试请求错误的额外重试次数。 |
| `llm.parse_retries` | `2` | 模型决策不可用或无效时的额外尝试次数。 |
| `llm.parameters` | `{}` | 所有 Agent 共用的其他模型请求参数。 |
| `llm.parameters.temperature` | 未指定 | 可选采样温度；模型服务支持时，可设为 `0` 以减少输出变化。 |

例如，将以下设置合并到检测配置的相应位置。根级参数应放在各节标题之前：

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

只传入所选服务支持的参数。`model`、`messages`、`stream` 等核心请求字段不能通过 `llm.parameters` 覆盖。API Key 和数据库凭据应保存在环境变量中。

| 阶段 | 并发单位 |
|---|---|
| Profiler | 相互独立的目标表 |
| Interpreter | 顺序执行 |
| Refiner | 相互独立的候选列对 |
| Verifier：多引用 | 相互独立的冲突组 |
| Verifier：循环引用 | 顺序消解循环 |

各阶段按顺序运行。`llm.concurrency` 不控制数据库查询或 SPIDER/HyUCC 的执行。修改模型设置、提示词、数据库背景或 Verifier 开关后，应使用新的输出目录；`--resume` 用于继续输入和配置一致的运行。

## 数据源

以下参数属于各个 `[[sources]]`。当前实现已在 CSV 和 MySQL 上测试，PostgreSQL、SQL Server 和跨库支持将在后续进一步更新。

| `sources` 内的参数 | 默认值 | 说明 |
|---|---|---|
| `name` | 必填 | 唯一且非空的数据源标识。 |
| `kind` | `"csv"` | 数据源适配器：`csv`、`mysql`、`postgres` 或 `sqlserver`。 |
| `path` | CSV 必填 | 存放含表头 CSV 文件的目录。 |
| `tables` | 全部可用表 | 可选表名列表，CSV 表名不包含 `.csv` 扩展名。 |
| `database` | SQL：连接中的数据库；CSV：空 | 保存到表标识中的数据库名称，不代替连接 URL。 |
| `schema` | SQL：数据库默认值；CSV：空 | 要读取的 schema，或 CSV 表的 schema 标识。 |
| `schemas` | 未设置 | SQL schema 列表，非空时优先于 `schema`。 |
| `encoding` | `"utf-8-sig"` | CSV 编码。 |
| `delimiter` | `","` | CSV 字段分隔符。 |
| `null_values` | `[""]` | 视为 NULL 的 CSV 字符串；未明确列出的 `NA`、`None`、`nan` 等非空文本保留原值。 |
| `types` | `{}` | 按表名、列名组织的 CSV 类型声明。 |
| `url_env` | `"LLM_FK_DATABASE_URL"` | 保存 SQLAlchemy 连接 URL 的环境变量，用于读取 SQL 元数据和统计。 |
| `jdbc_url_env` | 未设置 | 保存 JDBC URL 的环境变量；SPIDER/HyUCC 直接读取 SQL 数据时必填。 |
| `jdbc_user_env` / `jdbc_password_env` | 未设置 | 数据库需要认证时，提供 JDBC 用户名和密码的环境变量。 |

可以在对应数据源下增加 CSV 类型声明：

```toml
[[sources]]
name = "shop"
kind = "csv"
path = "tables"

[sources.types.orders]
order_id = "bigint"
order_date = "date"
```

这里 `tables/orders.csv` 必须包含 `order_id` 和 `order_date` 列。显式声明日期或时间类型时，值应采用支持的 ISO 格式；声明类型不会自动解析任意地区的日期写法。具有有效前导零的标识符应保留为文本。

## Java 与查询资源

附带的 Metanome 工具使用 JDK 21，配置和引用方式见 [README：Java 与 Metanome](README.zh.md#java-与-metanome)。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `discovery.cli_jar` | 未设置 | Metanome CLI JAR，运行 Java 发现算法时必填。 |
| `discovery.spider_jar` | 未设置 | SPIDER JAR，采用 SPIDER 发现 IND 时必填。 |
| `discovery.hyucc_jar` | 未设置 | HyUCC JAR，采用 HyUCC 发现 UCC 时必填。 |
| `discovery.jdbc_jars` | `[]` | SQL 输入所需 JDBC 驱动 JAR 列表；仅处理 CSV 时无需配置。 |
| `discovery.java` / `discovery.javac` | `"java"` / `"javac"` | Java 可执行文件名称或路径。 |
| `discovery.java_options` | `["-Xmx4g"]` | JVM 参数，`-Xmx` 控制最大堆内存，不是进程总内存。 |
| `discovery.timeout` | `0` | 发现算法通用超时，单位秒；`0` 表示不设置应用层时限。 |
| `discovery.ind.timeout` / `discovery.ucc.timeout` | 继承 `discovery.timeout` | 各发现算法独立的超时设置。 |
| `discovery.compile_timeout` | `120` | JDBC 桥接代码编译超时，单位秒。 |
| `discovery.temp_directory` | 系统临时目录 | 算法临时文件的父目录。 |
| `discovery.null_marker` | `"__LLM_FK_NULL__"` | 生成 Metanome CSV 输入时使用的 NULL 标记，不能与真实数据值相同。 |
| `sources.connect_timeout` | `120` | 连接超时，单位秒；`0` 表示不显式设置驱动连接超时。 |
| `sources.query_timeout` | `0` | Python 侧数据库查询超时，单位秒，执行方式取决于数据库和驱动。 |
| `sources.jdbc_query_timeout` | 继承 `query_timeout`，否则为 `0` | JDBC 查询超时，单位秒。 |
| `sources.jdbc_fetch_size` | `1000` | JDBC 每批读取数量的提示值。 |
| `sources.statistics_batch_size` | `16` | 每次统计查询合并的列数，宽表或查询开销较大时可以减小。 |

发现算法、编译和查询的超时值为 `0` 时，不设置应用层时限；这与必须为正数的 `llm.timeout` 不同。算法超时会终止操作，不会返回不完整的发现结果。
