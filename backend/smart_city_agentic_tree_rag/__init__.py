"""
Smart City Agentic Tree-RAG
多源异构数据 Agentic Tree-RAG 框架

核心组件:
- description_tree: 描述树（数据侧）
- query_tree: 查询树（查询侧）
- retrieval: 检索层（HNSW + BM25）
- tools: 开放工具注册表
- agent: Node Agent / Planner / Tree Judge
- evidence: 证据树
- data_agent: 数据代理（多源异构数据接入）
"""

__version__ = "0.1.0"

