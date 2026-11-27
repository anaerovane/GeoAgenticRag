# GeoJSON 惰性结构检索实施与验收记录

> **2026-10-12 补齐阶段更新**：本文件下文是第一次实施快照。候选字段编码排序、成本 frontier、选定 JSON 作用域流式读取、205 来源批量校验、46 项测试、108 次结构消融及真实检索 A/B 已在补齐阶段完成。当前完整记录见 [GeoJSON 优化补齐与验收记录](/home/wuzheng/IOC/ICDM/evaluation/geojson_completion_20261012/GEOJSON_OPTIMIZATION_ACCEPTANCE.md)。原快照中的“尚未实现”不代表当前状态；完整后端请求状态以新记录为准。


日期：2026-10-12。依据用户提供的 `Agentic_Tree_RAG_GeoJSON_Optimization.md` 实施。以下均为本次实际代码和运行记录，实验目录为 `ICDM/evaluation/geojson_lazy_20261012/`。

## 实际接入链路

```text
原有 Query Tree / NodeAgent
  → 原有 DescriptionTree.flat_search() / BM25 / HNSW / RRF / reranker
  → 已召回的文件级 Description Node + Pointer
  → MainAgent 选择并调用 GeoTool
  → 可选 search_json_structure
  → Sidecar 目录摘要 → 保守剪枝 → 按偏移读取真实 Feature
  → 同对象字段验证 / 必要时原始 geometry 判断
  → JSON Pointer + 原始属性、几何 + SHA256 + 完整性标记
  → Evidence Tree → 原有回答生成
```

新逻辑位于文件召回之后。调用者只能搜索已经拿到的 Pointer；新增包没有文件级向量召回入口。它不修改已有文件级评分，不给 Feature 建 HNSW 节点。自然语言编译使用 MainAgent 的现有 LLM。编译输出必须先通过声明式 AST 校验，之后由代码读取与验证数据。

## 改了哪些代码

| 位置 | 实际修改 |
|---|---|
| `geo_json_retrieval/config.py` | 环境开关、独立目录、正整数读取预算 |
| `sidecar_builder.py` | GeoJSON 流式解码、gzip/JSONL、普通 JSON 显式作用域、不可覆盖的 SHA256 寻址目录、原子发布、原文件与副本校验 |
| `schema_catalog.py` | 实际 JSON Pointer 字段、类型、有限精确值字典、数值范围、geometry 类型、保守 bbox；不展开数组元素到共享字段集合 |
| `predicate_ast.py` | 使用已有 LLM 编译、AST 校验、类型和操作白名单；未确认字段输出 concept，不编造行政代码 |
| `binding_resolver.py` | 同一 Feature 上合取验证；缺字段/类型/精确字典/数值边界才剪枝；数组跨元素绑定拒绝执行 |
| `geometry_verify.py` | Shapely 原始几何 predicates；米制 Point 距离走 WGS84 测地线；其他距离要求明确且单位为米的投影；引用 geometry 必须与来源 JSON Pointer 的内容一致 |
| `lazy_search.py` | block/Feature/字节/时间/结果数量预算；显式 incomplete、错误和 verified_empty |
| `evidence_adapter.py` | 真实 Feature 对象、来源节点、文件、hash、Pointer、字段验证和 geometry 来源 |
| `tools/geo_tool.py` | 新增可选操作和调用入口；失败保留原因并回退文件级能力；null geometry 不再导致统计崩溃 |
| `agent/main_agent.py` | 仅在启用的新 geo 调用中传现有 LLM 与来源节点 ID，保留 complete 状态 |
| `evidence/evidence_tree.py` | 在已有工具证据 metadata 保留 Feature 证据与完整性状态 |

本次没有修改 Query Tree 调度、NodeAgent、TreeManager、DescriptionTree、IndexRegistry、orchestrator、embedding 或服务端路由。工作区这些位置已有的未提交修改也未被回滚。其他模态没有增加调用路径。

## 数据保护

新增备份：`UrbanDataNode/backups/pre_json_lazy_20261012_104048/`。SQLite 通过只读连接的 backup API 快照，两个原有索引目录复制到同一备份目录。`manifest.json` 保存原文件大小及 SHA256。

主库只读检查：1,022 个 Description Node，626 条树边，`PRAGMA integrity_check=ok`。全部 16 个受保护数据库/索引文件在优化验证后与实施前 SHA256 相同。

Sidecar 位于 `UrbanDataNode/json_lazy_sidecar_v1/`，按内容 hash 寻址。Feature 随机访问采用 `data.blocks` 中的合法完整 JSON 对象副本，offset/length 位于 `blocks.jsonl`。这是本次采用的方案允许的随机访问副本方式，不修改源文件、不向主描述树插入节点。4 个真实源文件的 Sidecar 已构建；相同内容的上传副本可共享目录，但证据始终引用本次调用的实际路径。

## 开关与使用

自动展开默认关闭，遵循方案的部署步骤。测试中构造 `GeoTool(lazy_enabled=True)` 开启，并没有重启或更改原有生产服务配置。现有服务开启时使用：

```bash
JSON_LAZY_SEARCH_ENABLED=true
JSON_LAZY_SIDECAR_DIR=/home/wuzheng/IOC/ICDM/UrbanDataNode/json_lazy_sidecar_v1
```

主服务仍使用原有 `TREE_DB_PATH` 和 `TREE_INDEX_DIR`。新包不会改这两个变量。只有命中的 JSON/GeoJSON 且编译结果明确需要内部证据时，才做 Feature 验证。摘要问题通过原有文件级能力处理。

构建一个已知文件：

```bash
cd /home/wuzheng/IOC/ICDM
python -m smart_city_agentic_tree_rag.geo_json_retrieval.sidecar_builder /absolute/source.geojson --block-size 32
```

`GeoTool.search_json_structure(query, source_node_id, pointer, spec=None, llm_client=None, **budget)` 为工具操作接口。pointer 的 path 指向真实源文件；普通 JSON 必须显式提供 scope_pointer。spec 可由现有 LLM 编译，也可以由调用者提供确定 AST；两者共用同一验证器。没有增加独立 HTTP 检索接口。

默认预算：limit=20、max_blocks=128、max_features=10000、max_bytes=64MiB、timeout_ms=15000。limit 达到但未穷尽仍返回 complete=false，不能解释为精确语义 Top-K。时间预算在循环与编译返回后检查，不会强制取消已有 LLM 的正在执行的网络请求。

## 正确性与回归

`unittest.log`：29 项测试全部通过，覆盖同 Feature 绑定、跨数组元素拒绝、低基数字典、高基数保守读取、bool/number 区分、数值谓词、Feature Pointer 全量还原、gzip、普通 JSON 显式作用域、损坏/过期/缺失 Sidecar、原文件畸形、所有主要预算、geometry 来源核验、空间包含、米制距离、无效 geometry、不完整状态、MainAgent 和 Evidence Tree 接入，以及关闭开关的原有 GeoTool 行为。

`results.json`：从主库读取 4 个实际 GeoJSON 的原始 Pointer，对照独立全量解析 oracle 的 12 项检查全部通过。每个匹配对象的内容同时与原文件对应 Feature 比较。`frozen_testset.json` 保存来源 hash、AST 和 gold Feature 序号。

| 文件 | 检查 | Gold 数 | 解码 Feature 数 | 排除 Block 数 | Feature 读取字节 | 单次 ms |
|---|---|---:|---:|---:|---:|---:|
| mrt_stations.geojson | all_scope_roundtrip | 247 | 247 | 0 | 48859 | 1.959 |
| mrt_stations.geojson | exact_actual_field | 1 | 32 | 7 | 6308 | 0.995 |
| mrt_stations.geojson | geodesic_1000m | 4 | 247 | 0 | 48859 | 104.194 |
| bus_stop_volumes.geojson | all_scope_roundtrip | 5161 | 5161 | 0 | 1324637 | 40.487 |
| bus_stop_volumes.geojson | exact_actual_field | 1 | 32 | 161 | 8182 | 12.126 |
| bus_stop_volumes.geojson | numeric_gt | 2112 | 5161 | 0 | 1324637 | 37.059 |
| SupermarketsGEOJSON.geojson | all_scope_roundtrip | 526 | 526 | 0 | 408945 | 4.484 |
| SupermarketsGEOJSON.geojson | exact_actual_field | 1 | 32 | 16 | 24783 | 2.456 |
| SupermarketsGEOJSON.geojson | raw_html_contains | 11 | 192 | 11 | 149230 | 3.179 |
| MasterPlan2019PlanningAreaBoundaryNoSea.geojson | all_scope_roundtrip | 55 | 55 | 0 | 1647514 | 14.181 |
| MasterPlan2019PlanningAreaBoundaryNoSea.geojson | exact_actual_field | 1 | 32 | 1 | 1262302 | 11.826 |
| MasterPlan2019PlanningAreaBoundaryNoSea.geojson | raw_html_contains | 1 | 32 | 1 | 1262302 | 10.646 |

上表是单次正确性诊断，包含当次目录校验耗时，不是 P50/P95 性能基准。**每次查询目前额外完整读取源文件与 Sidecar 以核对 SHA256**；其字节数在 `integrity_bytes_read` 单独记录。因此 Feature 解码数减少不代表端到端 I/O 已经亚线性。目录首次构建成本和体积见 results.json 的 builds。

## 现有真实 API 的自然语言接入验证

`natural_language_integration.json` 保存配置中的 mimo-v2.6-flash 真实 API 返回后执行的结果，未保存凭证。

Query：`Find the MRT/LRT station whose stop_id is BP1 and return its name and geometry.`

MainAgent 使用主库已有节点 `node_bc149ac75205` 的真实 Pointer；LLM 编译为 `/properties/stop_id == BP1`，同时要求 name 和 geometry 存在。GeoTool 真实读取并验证后返回：

- JSON Pointer：`/features/0`
- name：`CHOA CHU KANG LRT STATION`
- stop_id：`BP1`
- geometry：Point `[103.7445537, 1.38483636]`
- verified：true；complete：true；tool_status：completed

本次验证从“已经召回的真实 Description Node”开始。没有将它宣称为文件级向量召回评测，也没有宣称调用了完整 `/api/v1/query` 服务或完成全系统吞吐测试。其他模态的检索代码未改，完整多模态 A/B Top-K 回归未执行。

## 完整性与实际实现边界

只有候选穷尽且没有原始几何验证失败时 complete=true；完整且没有匹配才标记 verified_empty。未绑定字段、缺 Sidecar、hash 不一致、读取预算停止或缺几何来源都保留原因。GeoTool 的摘要将不完整状态传入既有最终回答上下文，Evidence Tree 也保留完整对象和检查记录。

未知字段由现有 LLM 在实际 schema 路径中选择，未确认的 concept 返回 unresolved_binding。本次没有实现额外的语义候选向量排序；不会把一个低相似字段直接剪掉。GeoJSON 构建流式读取单个 Feature；普通 JSON 显式作用域的构建目前先完整解码文档，不能声称大型任意 JSON 已流式处理。HTML Description 保持原字符串，不抽取虚构列。完整 geometry 数值验证需要可选 Shapely/PyProj，当前测试解释器已安装，运行服务的其他 Python 环境需安装同一 requirements。

还未完成正式 P50/P95、多模态端到端 A/B、人工自然语言 gold、及论文消融。当前成果是按附件实施的可回滚文件内结构定位，不作为已证明的算法新颖性或论文收益。

## 复现

```bash
cd /home/wuzheng/IOC
PYTHONPATH=ICDM python -m unittest discover -s ICDM/smart_city_agentic_tree_rag/geo_json_retrieval/tests -v
PYTHONPATH=ICDM python -m smart_city_agentic_tree_rag.geo_json_retrieval.evaluate_real --output ICDM/evaluation/geojson_lazy_20261012
```

关闭 JSON_LAZY_SEARCH_ENABLED 即可恢复默认文件级路径；新 Sidecar 与备份可保留。没有删数据，也没有重训练模型。

