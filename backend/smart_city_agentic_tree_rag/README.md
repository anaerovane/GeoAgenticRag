# Smart City Agentic Tree-RAG

多源异构数据 Agentic Tree-RAG 框架

## 运行规范

当前代码必须遵守 [严格无回退运行规范](NO_FALLBACK_POLICY.md)。依赖、模型、模态索引、工具或持久化状态出错时，当前操作直接失败并返回错误；不能切换到其他模型、模态、工具、检索器或部分结果。V1–V6 历史说明中与此规则冲突的行为描述仅代表旧实现，不代表当前运行约束。

## 架构

```
用户 Query
    │
    ▼
┌─────────────┐
│   Planner   │ ──→ QueryTreeManager 初始化 Query Tree
└─────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│              Orchestrator                │
│ QueryTreeManager: 唯一 Query Tree 写入者 │
│                                         │
│ NodeAgent ──分支结果──→ MainAgent       │
│    ↑                     │              │
│    └──工具结果───────────┘              │
│    │                     │              │
│    └─ CRUD 提案 → Manager │              │
│                          ▼              │
│                Tool Registry             │
│                (仅 MainAgent 调用)       │
│                                         │
│ Evidence Tree 记录检索与工具证据         │
└─────────────────────────────────────────┘
    │
    ▼
┌──────────────┐
│Description   │
│Tree          │ ← 多源异构数据接入
│(数据侧)       │
└──────────────┘
    │
    ▼
┌──────────────┐
│Retrieval     │
│(HNSW + BM25) │
└──────────────┘
```

## 核心设计

### 1. Description Tree（描述树）
- **每个文件 → 一棵子树**（根节点 + 可选子节点）
- 描述文本面向检索（包含实体值，BM25 友好）
- 顶层社区发现（GraphRAG 风格）
- 支持增量摄入 + 合并

### 2. Query Tree（查询树）
- **结构约束**：至少 3 层任务节点（加问题根节点共至少 4 层），成功结果路径也必须达到该深度。必须包含真实的条件子节点及其 `activation_condition` / `activation_route_ids`；不合格的规划直接拒绝，不能用重复任务凑层数。
- **条件与延伸可追踪**：最终树保留未命中条件的 `pruned` 子树，记录选中的 `selected_route_id` / `selected_outcome`。动态新节点以 `origin=jev_add_child` 标记；成功叶子也会检查尚未覆盖的证据任务，但没有新证据缺口时不强制扩展。
- **Planner**: LLM 一次生成完整多层多模态树；每个节点列出可能结果及其对应的条件子节点，并标记 `always` 必经节点
- **NodeAgent**: 对每个已激活节点执行分支检索；有子节点的中间节点也会执行并返回结果
- **MainAgent**: 接收并分析分支返回；唯一有权选择和调用 Table、Geo、Document、Vision、TabICL 工具
- **JEV**: 读取节点结果，从 Planner 声明的 `outcome_routes` 中选一个结果路径，再提出 ADD_CHILD / UPDATE_NODE / COMPLETE / PRUNE
- **QueryTreeManager**: 独占 Query Tree 状态写入；校验 JEV 路径，自动调度必经节点，只激活所选条件节点
- **Evidence Tree**: 独立保留检索来源和工具结果；剪枝不会删除证据

### 3. Retrieval（检索层）
- **HNSW**: 语义检索（per-modality）
- **BM25**: 关键词精确匹配（共享）
- **RRF 融合**: 结合两种检索结果

### 4. Tools（开放工具）
- 不预定义 DataType→Tool 路由
- 运行时 LLM 选择工具
- 支持: TableTool, GeoTool, VisionTool, DocumentTool

### 5. Evidence Tree（证据树）
- 自底向上合并: 查询路径 + 检索路径 + 工具链 + 原始证据
- 生成结构化证据报告

## 使用

```python
from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
from smart_city_agentic_tree_rag.tools.table_tool import TableTool
from smart_city_agentic_tree_rag.agent.orchestrator import Orchestrator
from smart_city_agentic_tree_rag.embedding import EmbeddingService

# 初始化
desc_tree = DescriptionTree(
    db_path="description.db",
    index_dir="./indices",
    embedding_service=EmbeddingService(method="bge"),
)

# 摄入数据
desc_tree.ingest_file("data/facilities.csv")
desc_tree.ingest_file("data/districts.geojson")

# 注册工具
tool_registry = ToolRegistry()
tool_registry.register(TableTool())

# 创建协调器
orchestrator = Orchestrator(
    description_tree=desc_tree,
    tool_registry=tool_registry,
)

# 查询
result = orchestrator.run("查找 T2000 交通枢纽的详细信息")
print(result["answer"])
```

## 数据支持

数据接入与检索的强制规则见 [NO_FALLBACK_POLICY.md](NO_FALLBACK_POLICY.md)。CSV/TSV 使用严格 UTF-8；Excel/Parquet 在专用解析器配置前直接报不支持。任何解析、索引、模型、工具或分支错误都会作为当前请求错误返回，不会切换实现或给出部分成功。

| 格式 | Agent | 子树结构 |
|------|-------|---------|
| CSV/TSV | CSVAgent | 严格 UTF-8 解析，根 + 全部可枚举实体列子节点 |
| GeoJSON | GeoJSONAgent | 根 + 几何类型子节点 |
| GIS vector (`.shp`, `.gpkg`, `.gml`, `.kml`, `.gpx`, zipped Shapefile) | GISAgent | 单个描述节点；节点元数据保存图层、CRS、范围、几何类型和字段，Pointers 指向原文件/图层 |
| GIS raster (`.tif`, `.tiff`, `.vrt`) | GISAgent | 单个描述节点；节点元数据保存 CRS、范围、分辨率和波段信息，Pointer 指向原栅格 |
| PDF | PDFAgent | 根 + 章节子节点 |
| Image | ImageAgent | 单个描述节点；文本描述、图像表示和原图 Pointer 关联到同一节点 |
| TXT/MD | TextAgent | 根 + 段落子节点 |

Excel/Parquet 当前未配置专用解析器，接入时直接报不支持，不会交给 CSV 解析器误读。CSV/TSV 使用 UTF-8（可带 BOM）；PDF、图片和 GIS 使用其明确配置的单一处理路径，解析或服务失败直接报错，不生成空结果。

## 运行 Demo

安装 Tree-RAG 严格运行依赖（包括 HNSW、XGrammar、Transformers 和 PEFT）：

```bash
python -m pip install -r /home/wuzheng/IOC/ICDM/smart_city_agentic_tree_rag/requirements-strict-runtime.txt
PYTHONPATH=/home/wuzheng/IOC/ICDM:/home/wuzheng/IOC/ICDM/mst-rag \
    python smart_city_agentic_tree_rag/examples/demo_full_pipeline.py
```

## 目录结构

```
smart_city_agentic_tree_rag/
├── agent/              # Orchestrator 主协调器
├── data_agent/         # 多源异构数据接入
├── description_tree/   # 描述树（数据侧）
├── evidence/           # 证据树
├── embedding.py        # Embedding 封装
├── llm/                # LLM 客户端 + 描述生成
├── query_tree/         # Planner、NodeAgent、QueryTreeManager 与 Query Tree
├── retrieval/          # HNSW + BM25 检索
├── storage/            # SQLite 存储
├── tools/              # 开放工具注册表
└── examples/           # 示例
```

### 图像多模态表示

每张图片只创建一个 Description Tree 节点。文本描述的 BGE 向量和图像的 CLIP 向量分别登记在同一节点 ID 下；图片模态 Query Tree 节点使用 CLIP 文本编码器生成查询向量，在 `image` HNSW 索引中检索，文本模态仍使用原 BGE 向量。CLIP 按需加载；首次使用需要 Torch、Transformers 和 Pillow，可用 `CITY_CLIP_MODEL`、`CITY_CLIP_DEVICE` 配置模型和设备。

### 地理多模态表示

GIS 文件同样只创建一个描述节点。该节点保留原始文件/图层 Pointer，并在元数据中记录坐标参考系、空间范围、图层字段、几何类型或栅格波段等信息；`text` 表示对节点描述编码，`geo` 表示把该节点的地理元数据序列化后编码。Query Tree 的 `geo` 模态选择 `geo` HNSW 表示；`text` 与 `image` 分别选择各自表示。三者共享同一个 node ID 和节点 Pointer，BM25、RRF、reranker 的检索流程不变。

## 当前职责边界

1. **双树耦合**: Description Tree 组织数据描述和 Pointer；Query Tree 表示本次问题的分支与状态。
2. **完整条件树**: Planner 在执行前生成多层树、每个节点的可能结果到子节点的显式映射，以及 `always` 必经节点。条件路径按 `route_id` 标识；引用必须是当前节点的直接子节点。
3. **分支级闭环**: 每个已激活节点（包括有孩子的中间节点）完成检索和 MainAgent 工具处理后，JEV 选择已声明结果路径并提出树操作；QueryTreeManager 自动激活该路径的条件孩子和所有必经孩子。
4. **树的单一写入者**: JEV 只提交 `selected_route_id` 和 ADD_CHILD / UPDATE_NODE / COMPLETE / PRUNE；QueryTreeManager 校验并写入 Query Tree。NodeAgent 与 MainAgent 不修改全局树。
5. **工具权限集中**: MainAgent 接收分支结果、分析检索候选，并独占 Tool Registry 的选择和调用权限。
6. **证据独立保留**: Evidence Tree 记录来源和工具输出，Query Tree 分支剪枝不删除已采集证据。

## JEV Query Tree 决策

JEV 在每个已激活节点完成 Description Tree 检索及 MainAgent 工具处理后，读取当前分支、原始问题、工具结果和预先声明的路由，输出 `selected_route_id` 及一个树操作。节点即使有子节点也会执行。必经子节点始终调度；所选 route 指向的条件子节点调度；其余条件分支保留在树中并标记为 PRUNED。

### Request-scoped component ablations

Both `POST /api/v1/query` and `POST /api/v1/query/stream` accept
`{"ablation":{"remove":[...]}}`. Allowed values are `reranker`,
`dynamic_addition`, `jev`, and `pruning`, matching the ablation experiment
sheet. The response records the applied names in
`ablation.removed_components`. Unknown or duplicate names are rejected.

- `reranker`: disables cross-encoder reranking while preserving HNSW, BM25, and
  RRF retrieval.
- `dynamic_addition`: skips evidence-based follow-up candidate generation; the
  initial planned tree still runs.
- `jev`: replaces JEV route, tool-selection, and follow-up decisions with real
  schema-constrained calls to the separately configured planner LLM. This arm
  is unavailable when `CITY_LLM_PROVIDER=local-jev`.
- `pruning`: removes the JEV `PRUNE` action and activates every preplanned
  conditional child, including children the selected route would normally omit.

The component list is request-scoped, so simultaneous baseline and ablation
queries do not mutate shared service configuration. The Experiment QTroute
adapter forwards the same object under `other.ablation.remove` for `/run` and
`/run/stream`.

JEV 默认直接加载本机已有的 `Qwen/Qwen3.5-0.8B`，不挂载 cityjev 或其他 adapter。默认启动 3 个独立模型实例，支持最多 3 个分支同时执行 JEV 决策；通过 `CITY_JEV_PARALLEL_INSTANCES` 与 `CITY_MAX_PARALLEL_NODES` 配置。模型缺失、语法编译或生成失败时，请求报错，不回退到其他模型或候选直通路径。输出通过 XGrammar JSON Schema 约束解码，route ID 限于当前节点已声明的路由；QueryTreeManager 再验证该路由并执行树更新，是唯一树写入者。

```bash
CITY_JEV_MODEL=Qwen/Qwen3.5-0.8B
CITY_JEV_DEVICE=cpu
CITY_JEV_PARALLEL_INSTANCES=3
CITY_MAX_PARALLEL_NODES=3
CITY_JEV_TREE_DECISIONS_ENABLED=1
CITY_RERANKER_MODEL=/home/wuzheng/IOC/ICDM/city_reranker_finetune/output/bge-city-expanded-v0.3.1
CITY_PLANNER_SOURCE_CANDIDATES=8
CITY_LLM_MAX_CONCURRENT_REQUESTS=3
CITY_LLM_MAX_RETRIES=2
```

`CITY_JEV_TREE_DECISIONS_ENABLED` 必须启用；关闭时服务启动失败，不会绕过 JEV。快速和报告模式的 Planner 都先检索 Description Tree 候选，再生成执行树；节点检索继续由相应模态的 HNSW、BM25、RRF 和 reranker 完成。决策动作、理由及实际 Qwen 模型 ID 会记入分支事件及前端节点详情。TabICL 仍由 MainAgent 在表格预测分支中调用，不与 JEV 合并。

