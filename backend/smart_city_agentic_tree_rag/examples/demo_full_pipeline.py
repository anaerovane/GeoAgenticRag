"""
完整流程演示

1. 初始化 Description Tree
2. 摄入测试数据（CSV + GeoJSON + PDF）
3. 初始化 Tool Registry
4. 运行 Orchestrator 处理查询
5. 输出结果 + 证据报告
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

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

    # 创建临时目录
    tmpdir = tempfile.mkdtemp(prefix="smart_city_demo_")
    print(f"临时目录: {tmpdir}")

    # 创建测试数据
    test_data = create_test_data(tmpdir)
    print(f"测试数据: {list(test_data.keys())}")

    # 1. 初始化 Description Tree
    db_path = os.path.join(tmpdir, "description.db")
    index_dir = os.path.join(tmpdir, "indices")

    # 使用项目配置的 BGE embedding
    embedding_service = EmbeddingService(method="bge")

    desc_tree = DescriptionTree(
        db_path=db_path,
        index_dir=index_dir,
        embedding_service=embedding_service,
        llm_client=None,  # 无 LLM 时使用启发式
    )

    # 2. 摄入数据
    print("\n--- 摄入数据 ---")
    for name, path in test_data.items():
        result = desc_tree.ingest_file(path)
        if result:
            print(f"  {name}: {len(result.all_nodes)} 个描述节点")

    print(f"\nDescription Tree 统计: {desc_tree.stats}")

    # 3. 初始化 Tool Registry
    tool_registry = ToolRegistry()
    tool_registry.register(TableTool())
    tool_registry.register(GeoTool())
    tool_registry.register(DocumentTool())
    tool_registry.register(VisionTool())

    print(f"\n工具注册: {[t['name'] for t in tool_registry.list_tools()]}")

    # 4. 初始化 Orchestrator
    orchestrator = Orchestrator(
        description_tree=desc_tree,
        tool_registry=tool_registry,
        llm_client=None,  # 无 LLM 时使用启发式
        embedding_service=embedding_service,
        max_rounds=3,
    )

    # 5. 执行查询
    queries = [
        "查找 T2000 交通枢纽的详细信息",
        "哪些幼儿园在海淀区?",
        "交通拥堵的主要节点在哪里?",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"{'='*60}")

        result = orchestrator.run(query)

        print(f"\n回答: {result['answer']}")
        print(f"执行轮数: {result['rounds']}")
        print(f"证据数量: {result['evidence_count']}")
        print(f"证据报告: {json.dumps(result['evidence_report'], ensure_ascii=False, indent=2)}")

    # 清理
    desc_tree.close()
    print(f"\n完成。临时数据保留在: {tmpdir}")


if __name__ == "__main__":
    main()

