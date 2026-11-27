"""
用 dataraw 真实数据 + LLM 完整演示

数据源: mst-rag/dataraw/ 目录
- Kindergartens.geojson (448个幼儿园)
- CocurricularactivitiesCCAs.csv
- ListingofCentres.csv

LLM:
- LongCat-2.0: 文本推理 (Planner/TreeJudge/Description/Answer)
- LongCat-2.5-Preview: 多模态 (图片理解)
"""
from __future__ import annotations

import sys
import os
import logging
import json
from pathlib import Path

# 设置路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "mst-rag"))

# 加载 .env
env_path = Path("/home/wuzheng/IOC/.env")
for line in env_path.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# 数据目录
DATARAW_DIR = Path(__file__).resolve().parent.parent.parent / "mst-rag" / "dataraw"


def main():
    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from smart_city_agentic_tree_rag.tools.registry import ToolRegistry
    from smart_city_agentic_tree_rag.tools.table_tool import TableTool
    from smart_city_agentic_tree_rag.tools.geo_tool import GeoTool
    from smart_city_agentic_tree_rag.tools.document_tool import DocumentTool
    from smart_city_agentic_tree_rag.tools.vision_tool import VisionTool
    from smart_city_agentic_tree_rag.agent.orchestrator import Orchestrator
    from smart_city_agentic_tree_rag.embedding import EmbeddingService

    # ─── 初始化 LLM ─────────────────────────────────────
    from mst_rag.llm.llm_client import get_llm, reset_llm
    from openai import OpenAI

    # 确认 env 已加载
    assert os.getenv("LONGCAT_API_KEY"), "LONGCAT_API_KEY 未加载"

    # 文本 LLM (LongCat-2.0)
    reset_llm()
    llm = get_llm(temperature=0.0, max_tokens=4096)
    print(f"文本 LLM: {llm.model_name if hasattr(llm, 'model_name') else llm}")

    # 多模态 LLM (LongCat-2.5-Preview)
    vision_client = OpenAI(
        base_url=os.getenv("LONGCAT_BASE_URL"),
        api_key=os.getenv("LONGCAT_API_KEY"),
    )

    # ─── 测试多模态 ─────────────────────────────────────
    print("\n--- 测试多模态 LLM ---")
    import base64
    img_path = "/home/wuzheng/IOC/IOT/test_img.png"
    if os.path.exists(img_path):
        # test_img.png 太小，换一张
        img_path = str(Path(__file__).resolve().parent.parent.parent / "mst-rag" / "frontend-query-result.png")

    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    resp = vision_client.chat.completions.create(
        model="LongCat-2.5-Preview",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                {"type": "text", "text": "这张图片显示的是什么系统？简要描述。"},
            ],
        }],
        max_tokens=1000,
    )
    if resp.choices and resp.choices[0].message.content:
        print(f"多模态响应: {resp.choices[0].message.content[:300]}")
    else:
        print(f"多模态响应为空. Response: {resp}")

    # ─── 初始化 Description Tree ────────────────────────
    print("\n--- 初始化 Description Tree ---")
    embedding_service = EmbeddingService(method="bge")

    desc_tree = DescriptionTree(
        db_path=":memory:",
        index_dir="/tmp/smart_city_indices",
        embedding_service=embedding_service,
        llm_client=llm,
    )

    # ─── 摄入 dataraw 数据 ──────────────────────────────
    print("\n--- 摄入 dataraw 数据 ---")
    for fp in DATARAW_DIR.iterdir():
        if fp.is_file():
            try:
                result = desc_tree.ingest_file(fp)
                if result:
                    print(f"  {fp.name}: {len(result.all_nodes)} 个描述节点")
                    # 打印根节点描述
                    print(f"    根描述: {result.root_node.description[:100]}...")
            except Exception as e:
                print(f"  {fp.name}: 失败 - {e}")

    print(f"\n描述树统计: {desc_tree.stats}")

    # ─── 注册工具 ───────────────────────────────────────
    tool_registry = ToolRegistry()
    tool_registry.register(TableTool())
    tool_registry.register(GeoTool())
    tool_registry.register(DocumentTool(llm))

    # Vision tool 用多模态客户端
    vision_tool = VisionTool(llm, vision_subagent=None)
    # 替换 vision tool 的客户端为 LongCat-2.5-Preview
    vision_tool._vision_client = vision_client
    tool_registry.register(vision_tool)

    # ─── 初始化 Orchestrator ────────────────────────────
    orchestrator = Orchestrator(
        description_tree=desc_tree,
        tool_registry=tool_registry,
        llm_client=llm,
        embedding_service=embedding_service,
        max_rounds=3,
    )

    # ─── 执行查询 ───────────────────────────────────────
    queries = [
        "新加坡有哪些幼儿园?",
        "Ang Mo Kio 地区有什么设施?",
        "CCA 课程参与情况如何?",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"{'='*60}")

        result = orchestrator.run(query)

        print(f"\n回答:\n{result['answer']}")
        print(f"\n执行: {result['rounds']} 轮, {result['evidence_count']} 个证据")
        print(f"涉及文件: {result['evidence_report']['source_files']}")
        print(f"使用工具: {result['evidence_report']['tools_used']}")

    desc_tree.close()
    print("\n完成")


if __name__ == "__main__":
    main()

