"""
LLM 驱动的完整流程演示

使用 LongCat API (本地部署的模型):
- Planner: LLM 生成 Query Tree
- TreeJudge: LLM 判断节点去留
- Description Generator: LLM 生成面向检索的描述
- Answer Generation: LLM 生成最终回答
"""
from __future__ import annotations

import sys
import os
import logging
import tempfile
import json
from pathlib import Path

# 设置路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "mst-rag"))

# 加载 .env
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def create_test_data(tmpdir: str) -> dict:
    """创建测试数据"""
    data = {}

    # 1. CSV: 城市基础设施
    csv_content = """id,name,type,district,capacity,status,lat,lng
1,幼儿园A,幼儿园,海淀区,300,正常,39.99,116.31
2,幼儿园B,幼儿园,朝阳区,250,正常,39.95,116.45
3,小学A,小学,海淀区,800,正常,39.98,116.32
4,小学B,小学,朝阳区,600,拥挤,39.94,116.44
5,医院A,医院,海淀区,500,正常,39.97,116.30
6,医院B,医院,朝阳区,1200,超负荷,39.93,116.43
7,公园A,公园,海淀区,0,正常,39.96,116.29
8,公园B,公园,朝阳区,0,正常,39.92,116.42
9,T2000,交通枢纽,海淀区,50000,拥挤,39.98,116.31
10,地铁站A,地铁,海淀区,20000,正常,39.99,116.30
"""
    csv_path = os.path.join(tmpdir, "facilities.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(csv_content)
    data["csv"] = csv_path

    # 2. GeoJSON: 区域边界
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "海淀区", "population": 3500000, "area_km2": 431},
                "geometry": {"type": "Point", "coordinates": [116.30, 39.98]}
            },
            {
                "type": "Feature",
                "properties": {"name": "朝阳区", "population": 3800000, "area_km2": 471},
                "geometry": {"type": "Point", "coordinates": [116.43, 39.94]}
            },
        ]
    }
    geojson_path = os.path.join(tmpdir, "districts.geojson")
    with open(geojson_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, ensure_ascii=False)
    data["geojson"] = geojson_path

    # 3. TXT: 规划文档
    doc_content = """城市交通规划报告

摘要: 本报告分析了城市交通基础设施的现状和问题。

1. 交通拥堵状况
主要拥堵节点集中在海淀区和朝阳区的交界处。T2000 交通枢纽日均客流量超过50000人，处于拥挤状态。
医院B 日均门诊量超负荷运转。

2. 公共交通覆盖
地铁覆盖率在中心区域达到85%，但郊区仅有40%。

3. 建议
- 扩建 T2000 交通枢纽
- 新增地铁线路连接郊区
- 优化信号灯配时
"""
    doc_path = os.path.join(tmpdir, "traffic_plan.txt")
    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(doc_content)
    data["doc"] = doc_path

    return data


def main():
    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
    from smart_city_agentic_tree_rag.tools.table_tool import TableTool
    from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
    from smart_city_agentic_tree_rag.tools.document_tool import DocumentTool
    from smart_city_agentic_tree_rag.tools.vision_tool import VisionTool
    from smart_city_agentic_tree_rag.agent.orchestrator import Orchestrator
    from smart_city_agentic_tree_rag.embedding import EmbeddingService

    # 初始化 LLM
    from mst_rag.llm.llm_client import get_llm
    llm = get_llm(temperature=0.0, max_tokens=4096)
    if llm is None:
        logger.error("LLM 初始化失败，请检查 .env 文件")
        return

    # 创建临时目录
    tmpdir = tempfile.mkdtemp(prefix="smart_city_llm_demo_")
    print(f"临时目录: {tmpdir}")

    # 创建测试数据
    test_data = create_test_data(tmpdir)

    # 1. 初始化 Description Tree (带 LLM)
    db_path = os.path.join(tmpdir, "description.db")
    index_dir = os.path.join(tmpdir, "indices")

    embedding_service = EmbeddingService(method="bge")

    desc_tree = DescriptionTree(
        db_path=db_path,
        index_dir=index_dir,
        embedding_service=embedding_service,
        llm_client=llm,
    )

    # 2. 摄入数据
    print("\n--- 摄入数据 ---")
    for name, path in test_data.items():
        result = desc_tree.ingest_file(path)
        if result:
            print(f"  {name}: {len(result.all_nodes)} 个描述节点")

    # 打印描述树结构
    tree_struct = desc_tree.get_tree_structure()
    print(f"\n描述树结构:")
    print(json.dumps(tree_struct, ensure_ascii=False, indent=2)[:2000])

    # 3. 初始化 Tool Registry
    tool_registry = ToolRegistry()
    tool_registry.register(TableTool())
    tool_registry.register(GeoTool())
    tool_registry.register(DocumentTool(llm))
    tool_registry.register(VisionTool(llm))

    # 4. 初始化 Orchestrator (带 LLM)
    orchestrator = Orchestrator(
        description_tree=desc_tree,
        tool_registry=tool_registry,
        llm_client=llm,
        embedding_service=embedding_service,
        max_rounds=3,
    )

    # 5. 执行查询
    queries = [
        "T2000 交通枢纽的详细信息是什么?",
        "海淀区的幼儿园有哪些?",
        "哪些设施处于拥挤或超负荷状态?",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"{'='*60}")

        result = orchestrator.run(query)

        print(f"\n回答: {result['answer']}")
        print(f"执行轮数: {result['rounds']}")
        print(f"证据数量: {result['evidence_count']}")

        print(f"\nQuery Tree 结构:")
        print(json.dumps(result['query_tree'], ensure_ascii=False, indent=2)[:1500])

        print(f"\n证据报告:")
        report = result['evidence_report']
        print(f"  总证据数: {report['total_evidence']}")
        print(f"  按类型: {report['evidence_by_type']}")
        print(f"  涉及文件: {report['source_files']}")
        print(f"  使用工具: {report['tools_used']}")

    desc_tree.close()
    print(f"\n完成。临时数据: {tmpdir}")


if __name__ == "__main__":
    main()

