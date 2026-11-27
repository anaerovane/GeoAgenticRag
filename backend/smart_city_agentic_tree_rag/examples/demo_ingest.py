"""
Demo: 摄入数据文件到 Description Tree

用法:
    python demo_ingest.py <file_or_directory>
"""
from __future__ import annotations

import sys
import logging
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from smart_city_agentic_tree_rag.description_tree import DescriptionTree
from smart_city_agentic_tree_rag.embedding import get_embedding_service
from mst_rag.llm.client import get_llm


def main():
    if len(sys.argv) < 2:
        print("Usage: python demo_ingest.py <file_or_directory>")
        sys.exit(1)

    target = sys.argv[1]
    target_path = Path(target)

    if not target_path.exists():
        print(f"Path not found: {target}")
        sys.exit(1)

    # 初始化服务
    embedding_service = get_embedding_service(method="bge")
    llm_client = get_llm()

    # 初始化 Description Tree
    tree = DescriptionTree(
        db_path="demo_description_tree.db",
        index_dir="./demo_indices",
        embedding_service=embedding_service,
        llm_client=llm_client,
    )

    # 摄入文件
    if target_path.is_file():
        result = tree.ingest_file(target_path)
        if result:
            print(f"\nIngested: {target_path.name}")
            print(f"  Root node: {result.root_node.description[:100]}")
            print(f"  Children: {len(result.child_nodes)}")
            for child in result.child_nodes:
                print(f"    - {child.description[:80]}")
    elif target_path.is_dir():
        results = tree.ingest_directory(target_path)
        print(f"\nIngested {len(results)} files from {target_path}")
        for r in results:
            print(f"  {r.source_file}: {r.root_node.description[:60]}")

    # 打印统计
    stats = tree.stats
    print(f"\nTree stats: {stats}")

    # 保存
    tree.save()
    tree.close()


if __name__ == "__main__":
    main()

