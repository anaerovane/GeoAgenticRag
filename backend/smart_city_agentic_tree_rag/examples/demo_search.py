"""
Demo: 在 Description Tree 中检索

用法:
    python demo_search.py "查询关键词"
"""
from __future__ import annotations

import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

sys.path.insert(0, str(Path(__file__).parent.parent))

from smart_city_agentic_tree_rag.description_tree import DescriptionTree
from smart_city_agentic_tree_rag.embedding import get_embedding_service


def main():
    if len(sys.argv) < 2:
        print("Usage: python demo_search.py <query>")
        sys.exit(1)

    query = " ".join(sys.argv[1:])

    # 初始化
    embedding_service = get_embedding_service(method="bge")

    tree = DescriptionTree(
        db_path="demo_description_tree.db",
        index_dir="./demo_indices",
        embedding_service=embedding_service,
    )
    tree.load()

    # 检索
    print(f"\nQuery: {query}")
    print("=" * 60)

    results = tree.search(query=query, top_k=10)

    for i, (node, score) in enumerate(results, 1):
        print(f"\n{i}. [Score: {score:.4f}] {node.description[:100]}")
        if node.pointers:
            for ptr in node.pointers:
                print(f"   Pointer: {ptr.get('type', '?')} → {ptr.get('path', '?')}")

    tree.close()


if __name__ == "__main__":
    main()

