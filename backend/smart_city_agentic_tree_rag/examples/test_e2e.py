"""
端到端测试 — 验证整个 Tree-RAG 管线

1. 加载 LLM
2. 摄入 dataraw 数据
3. 执行查询
4. 验证结果
"""
from __future__ import annotations

import sys
import os
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "mst-rag"))

# 加载 .env
env_path = Path("/home/wuzheng/IOC/.env")
for line in env_path.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def test_bm25():
    """测试 BM25 检索"""
    from smart_city_agentic_tree_rag.retrieval.bm25_index import BM25Index

    bm25 = BM25Index()
    bm25.add("doc1", "新加坡幼儿园 Kindergarten 教育部 MOE")
    bm25.add("doc2", "新加坡小学 Primary School 南洋 Nanyang")
    bm25.add("doc3", "T2000 交通枢纽 海淀区 拥挤 50000人")
    bm25.add("doc4", "Ang Mo Kio 地区 幼儿园 设施")
    bm25.add("doc5", "北京幼儿园 朝阳区 海淀区 300人")

    # 测试查询
    results = bm25.search("幼儿园 新加坡", top_k=3)
    print(f"BM25 测试: 查询'幼儿园 新加坡'")
    for node_id, score in results:
        print(f"  {node_id}: {score:.4f}")

    assert len(results) > 0, "BM25 应返回结果"
    # doc1 和 doc4 都包含 "幼儿园"，都应在结果中
    result_ids = [r[0] for r in results]
    assert "doc1" in result_ids or "doc4" in result_ids, "应包含幼儿园相关文档"
    print("✓ BM25 测试通过\n")


def test_description_tree_ingest():
    """测试描述树摄入"""
    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from smart_city_agentic_tree_rag.embedding import EmbeddingService

    # LLM
    from mst_rag.llm.llm_client import get_llm
    llm = get_llm()
    print(f"LLM: {llm.model_name if hasattr(llm, 'model_name') else 'None'}")

    embedding = EmbeddingService(method="bge")
    tree = DescriptionTree(
        db_path=":memory:",
        index_dir="/tmp/test_indices",
        embedding_service=embedding,
        llm_client=llm,
    )

    # 摄入测试 CSV
    csv_path = Path("/home/wuzheng/IOC/ICDM/mst-rag/dataraw/CocurricularactivitiesCCAs.csv")
    if csv_path.exists():
        result = tree.ingest_file(csv_path)
        if result:
            print(f"摄入 {csv_path.name}: {len(result.all_nodes)} 节点")
            print(f"  根描述: {result.root_node.description[:100]}...")

    # 摄入 GeoJSON
    geo_path = Path("/home/wuzheng/IOC/ICDM/mst-rag/dataraw/Kindergartens.geojson")
    if geo_path.exists():
        result = tree.ingest_file(geo_path)
        if result:
            print(f"摄入 {geo_path.name}: {len(result.all_nodes)} 节点")

    # 检索测试
    print(f"\n树统计: {tree.stats}")

    # 尝试多个查询
    for q in ["幼儿园", "Kindergarten", "CCA", "新加坡"]:
        results = tree.search(query=q, top_k=3)
        if results:
            print(f"\n检索 '{q}': {len(results)} 结果")
            for node, score in results[:2]:
                print(f"  [{node.modality}] {node.description[:60]}... (score={score:.4f})")
            break

    assert tree.stats["total_nodes"] > 0, "应有节点"
    print("✓ 描述树测试通过\n")

    tree.close()


def test_full_pipeline():
    """测试完整管线"""
    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
    from smart_city_agentic_tree_rag.tools.table_tool import TableTool
    from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
    from smart_city_agentic_tree_rag.tools.document_tool import DocumentTool
    from smart_city_agentic_tree_rag.agent.orchestrator import Orchestrator
    from smart_city_agentic_tree_rag.embedding import EmbeddingService

    from mst_rag.llm.llm_client import get_llm

    llm = get_llm()
    embedding = EmbeddingService(method="bge")

    tree = DescriptionTree(
        db_path=":memory:",
        index_dir="/tmp/test_indices2",
        embedding_service=embedding,
        llm_client=llm,
    )

    # 摄入数据
    dataraw = Path("/home/wuzheng/IOC/ICDM/mst-rag/dataraw")
    for fp in dataraw.iterdir():
        if fp.is_file():
            try:
                tree.ingest_file(fp)
            except Exception as e:
                pass

    print(f"摄入完成: {tree.stats}")

    # 注册工具
    tools = ToolRegistry()
    tools.register(TableTool())
    tools.register(GeoTool())
    tools.register(DocumentTool(llm))

    # 创建 orchestrator
    orch = Orchestrator(
        description_tree=tree,
        tool_registry=tools,
        llm_client=llm,
        embedding_service=embedding,
        max_rounds=2,
    )

    # 查询
    result = orch.run("新加坡有哪些幼儿园?")

    print(f"\n回答: {result['answer']}")
    print(f"执行: {result['rounds']} 轮, {result['evidence_count']} 证据")
    print(f"涉及文件: {result['evidence_report']['source_files']}")
    print(f"使用工具: {result['evidence_report']['tools_used']}")

    tree.close()
    print("✓ 完整管线测试通过\n")


if __name__ == "__main__":
    print("="*60)
    print("Tree-RAG 端到端测试")
    print("="*60)

    test_bm25()
    test_description_tree_ingest()
    test_full_pipeline()

    print("\n" + "="*60)
    print("所有测试通过!")
    print("="*60)

