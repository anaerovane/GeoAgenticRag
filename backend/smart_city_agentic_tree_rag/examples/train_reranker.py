"""
Reranker 训练脚本

用法:
1. 收集训练数据 (从检索结果挖掘 + 手动标注)
2. 训练 cross-encoder
3. 保存模型

示例:
    python examples/train_reranker.py \
        --queries queries.txt \
        --data-dir ./training_data \
        --output-dir ./reranker_model \
        --epochs 3
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "mst-rag"))

# 加载 .env
env_path = Path("/home/wuzheng/IOC/.env")
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train Cross-Encoder Reranker")
    parser.add_argument("--queries", type=str, help="查询文本文件 (每行一个)")
    parser.add_argument("--training-data", type=str, help="已有训练数据 JSON 文件")
    parser.add_argument("--data-dir", type=str, default="./training_data", help="训练数据目录")
    parser.add_argument("--output-dir", type=str, default="./reranker_model", help="模型输出目录")
    parser.add_argument("--model-name", type=str, default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--top-k", type=int, default=50, help="检索 Top-K 挖掘负样本")
    parser.add_argument("--num-negatives", type=int, default=5, help="每个 query 的负样本数")
    parser.add_argument("--collect-only", action="store_true", help="只收集数据不训练")
    args = parser.parse_args()

    from smart_city_agentic_tree_rag.retrieval.reranker_trainer import RerankerTrainer
    from smart_city_agentic_tree_rag.embedding import EmbeddingService
    from smart_city_agentic_tree_rag.description_tree.tree import DescriptionTree
    from mst_rag.llm.llm_client import get_llm

    # LLM (可选，用于辅助标注)
    llm = get_llm(temperature=0.0, max_tokens=512)
    trainer = RerankerTrainer(model_name=args.model_name, llm_client=llm)

    # 1. 加载已有训练数据
    if args.training_data:
        trainer.load_training_data(args.training_data)

    # 2. 从查询收集训练数据
    if args.queries:
        queries = Path(args.queries).read_text().strip().splitlines()
        queries = [q.strip() for q in queries if q.strip()]
        logger.info(f"Loaded {len(queries)} queries")

        # 初始化索引
        embedding = EmbeddingService(method="bge")
        tree = DescriptionTree(
            db_path=":memory:",
            index_dir="/tmp/reranker_train_indices",
            embedding_service=embedding,
            llm_client=llm,
        )

        # 摄入数据
        dataraw = Path("/home/wuzheng/IOC/ICDM/mst-rag/dataraw")
        if dataraw.exists():
            for fp in dataraw.iterdir():
                if fp.is_file():
                    try:
                        tree.ingest_file(fp)
                    except Exception:
                        pass

        logger.info(f"Indexed {tree.stats['total_nodes']} nodes")

        # 收集训练样本
        trainer.collect_from_retrieval(
            queries=queries,
            index_registry=tree.index_registry,
            embedding_service=embedding,
            top_k=args.top_k,
            num_negatives=args.num_negatives,
        )

    # 3. 保存训练数据
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_training_data(data_dir / "training_data.json")

    if args.collect_only:
        logger.info(f"Data collection complete. {trainer.stats}")
        return

    # 4. 训练
    if trainer.stats["total_samples"] == 0:
        logger.error("No training data available. Use --queries or --training-data")
        return

    logger.info(f"Starting training: {trainer.stats['total_samples']} samples")
    result = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        output_dir=args.output_dir,
    )

    logger.info(f"Training result: {result}")


if __name__ == "__main__":
    main()

