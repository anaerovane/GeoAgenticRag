"""
Description Tree 存储层 — SQLite

存储内容:
- description_nodes: 节点主表
- representations: 节点表征（引用，实际向量在索引中）
- tree_edges: 树的父子关系
- communities: 顶层社区（合并结果）
"""
from __future__ import annotations

import json
import sqlite3
import logging
import threading
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class DescriptionNode:
    """描述树节点"""
    node_id: str
    description: str
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    pointers: list[dict] = field(default_factory=list)
    representation_refs: dict[str, str] = field(default_factory=dict)
    modality: str = "text"
    source_file: str = ""
    community_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DescriptionNode":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class DescriptionTreeStore:
    """Description Tree SQLite 存储"""

    def __init__(self, db_path: str = "description_tree.db"):
        self.db_path = Path(db_path)
        # Node Agents perform Description Tree lookups concurrently. Keep one
        # SQLite connection per thread; sharing a single connection with
        # check_same_thread=False can mix cursor/row state across readers.
        self._thread_connections = threading.local()
        self._connections_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        connection = getattr(self._thread_connections, "connection", None)
        if connection is None:
            connection = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                check_same_thread=False,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA foreign_keys=ON")
            self._thread_connections.connection = connection
            with self._connections_lock:
                self._connections.append(connection)
        return connection

    def _init_db(self):
        """初始化数据库表"""
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS description_nodes (
                node_id TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                parent_id TEXT,
                pointers TEXT DEFAULT '[]',
                representation_refs TEXT DEFAULT '{}',
                modality DEFAULT 'text',
                source_file DEFAULT '',
                community_id TEXT,
                metadata TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS tree_edges (
                parent_id TEXT NOT NULL,
                child_id TEXT NOT NULL,
                PRIMARY KEY (parent_id, child_id),
                FOREIGN KEY (child_id) REFERENCES description_nodes(node_id)
            );

            CREATE TABLE IF NOT EXISTS communities (
                community_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                member_node_ids TEXT DEFAULT '[]',
                centroid_embedding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS queries (
                query_id TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                answer TEXT DEFAULT '',
                evidence_count INTEGER DEFAULT 0,
                rounds INTEGER DEFAULT 0,
                query_tree TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_nodes_parent ON description_nodes(parent_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_community ON description_nodes(community_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_source ON description_nodes(source_file);
            CREATE INDEX IF NOT EXISTS idx_nodes_modality ON description_nodes(modality);
            CREATE INDEX IF NOT EXISTS idx_queries_created ON queries(created_at);
        """)
        self.conn.commit()
        logger.info(f"DescriptionTreeStore initialized: {self.db_path}")

    # ─── CRUD 操作 ───────────────────────────────────────────────

    def insert_node(self, node: DescriptionNode) -> str:
        """插入节点"""
        self.conn.execute(
            """INSERT OR REPLACE INTO description_nodes
               (node_id, description, parent_id, pointers, representation_refs,
                modality, source_file, community_id, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.node_id,
                node.description,
                node.parent_id,
                json.dumps(node.pointers, ensure_ascii=False),
                json.dumps(node.representation_refs, ensure_ascii=False),
                node.modality,
                node.source_file,
                node.community_id,
                json.dumps(node.metadata, ensure_ascii=False),
                node.created_at,
            ),
        )

        # 更新树的边
        if node.parent_id:
            self.conn.execute(
                "INSERT OR REPLACE INTO tree_edges (parent_id, child_id) VALUES (?, ?)",
                (node.parent_id, node.node_id),
            )

        self.conn.commit()
        return node.node_id

    def update_node_representations(self, node: DescriptionNode):
        """Persist updated pointers and modality refs without replacing tree rows."""
        cursor = self.conn.execute(
            """UPDATE description_nodes
               SET pointers = ?, representation_refs = ?, metadata = ?
               WHERE node_id = ?""",
            (json.dumps(node.pointers, ensure_ascii=False),
             json.dumps(node.representation_refs, ensure_ascii=False),
             json.dumps(node.metadata, ensure_ascii=False), node.node_id),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"Cannot update missing Description Tree node: {node.node_id!r}.")
        self.conn.commit()

    def get_node(self, node_id: str) -> Optional[DescriptionNode]:
        """获取节点"""
        row = self.conn.execute(
            "SELECT * FROM description_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def get_children(self, node_id: str) -> list[DescriptionNode]:
        """获取子节点"""
        rows = self.conn.execute(
            """SELECT n.* FROM description_nodes n
               JOIN tree_edges e ON n.node_id = e.child_id
               WHERE e.parent_id = ?""",
            (node_id,),
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_root_nodes(self) -> list[DescriptionNode]:
        """获取所有根节点（无 parent）"""
        rows = self.conn.execute(
            "SELECT * FROM description_nodes WHERE parent_id IS NULL"
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_all_nodes(self) -> list[DescriptionNode]:
        """获取所有节点"""
        rows = self.conn.execute("SELECT * FROM description_nodes").fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_nodes_by_source(self, source_file: str) -> list[DescriptionNode]:
        """获取同一文件的所有节点"""
        rows = self.conn.execute(
            "SELECT * FROM description_nodes WHERE source_file = ?", (source_file,)
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_nodes_by_modality(self, modality: str) -> list[DescriptionNode]:
        """按模态获取节点"""
        rows = self.conn.execute(
            "SELECT * FROM description_nodes WHERE modality = ?", (modality,)
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def update_parent(self, node_id: str, new_parent_id: Optional[str]):
        """更新节点的父节点"""
        # 删除旧边
        self.conn.execute("DELETE FROM tree_edges WHERE child_id = ?", (node_id,))
        # 插入新边
        if new_parent_id:
            self.conn.execute(
                "INSERT INTO tree_edges (parent_id, child_id) VALUES (?, ?)",
                (new_parent_id, node_id),
            )
        # 更新 parent_id
        self.conn.execute(
            "UPDATE description_nodes SET parent_id = ? WHERE node_id = ?",
            (new_parent_id, node_id),
        )
        self.conn.commit()

    def delete_node(self, node_id: str):
        """删除节点及其子树"""
        # 递归删除子节点
        children = self.get_children(node_id)
        for child in children:
            self.delete_node(child.node_id)
        self.conn.execute("DELETE FROM tree_edges WHERE child_id = ?", (node_id,))
        self.conn.execute("DELETE FROM tree_edges WHERE parent_id = ?", (node_id,))
        self.conn.execute("DELETE FROM description_nodes WHERE node_id = ?", (node_id,))
        self.conn.commit()

    def delete_subtree_by_source(self, source_file: str):
        """删除同一文件的所有节点"""
        nodes = self.get_nodes_by_source(source_file)
        for node in nodes:
            if node.parent_id is None:
                self.delete_node(node.node_id)

    # ─── 社区操作 ────────────────────────────────────────────────

    def insert_community(self, community_id: str, name: str,
                         description: str, member_node_ids: list[str],
                         centroid_embedding: Optional[bytes] = None):
        """插入社区"""
        self.conn.execute(
            """INSERT OR REPLACE INTO communities
               (community_id, name, description, member_node_ids, centroid_embedding)
               VALUES (?, ?, ?, ?, ?)""",
            (community_id, name, description,
             json.dumps(member_node_ids, ensure_ascii=False),
             centroid_embedding),
        )
        # 更新成员的 community_id
        for nid in member_node_ids:
            self.conn.execute(
                "UPDATE description_nodes SET community_id = ? WHERE node_id = ?",
                (community_id, nid),
            )
        self.conn.commit()

    def get_community(self, community_id: str) -> Optional[dict]:
        """获取社区"""
        row = self.conn.execute(
            "SELECT * FROM communities WHERE community_id = ?", (community_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "community_id": row["community_id"],
            "name": row["name"],
            "description": row["description"],
            "member_node_ids": json.loads(row["member_node_ids"]),
            "centroid_embedding": row["centroid_embedding"],
        }

    def get_all_communities(self) -> list[dict]:
        """获取所有社区"""
        rows = self.conn.execute("SELECT * FROM communities").fetchall()
        return [
            {
                "community_id": r["community_id"],
                "name": r["name"],
                "description": r["description"],
                "member_node_ids": json.loads(r["member_node_ids"]),
            }
            for r in rows
        ]

    # ─── 工具方法 ────────────────────────────────────────────────

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> DescriptionNode:
        def load_json(value, field_name, expected_type):
            if value is None:
                raise ValueError(
                    f"Missing {field_name} JSON in Description Tree node {row['node_id']!r}."
                )
            try:
                parsed = json.loads(value)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Malformed {field_name} JSON in Description Tree node {row['node_id']!r}."
                ) from exc
            if not isinstance(parsed, expected_type):
                raise TypeError(
                    f"Description Tree node {row['node_id']!r} field {field_name!r} "
                    f"must decode to {expected_type.__name__}, got {type(parsed).__name__}."
                )
            return parsed

        return DescriptionNode(
            node_id=row["node_id"],
            description=row["description"],
            parent_id=row["parent_id"],
            pointers=load_json(row["pointers"], "pointers", list),
            representation_refs=load_json(row["representation_refs"], "representation_refs", dict),
            modality=row["modality"],
            source_file=row["source_file"],
            community_id=row["community_id"],
            metadata=load_json(row["metadata"], "metadata", dict),
            created_at=row["created_at"],
        )

    # ─── Query History ─────────────────────────────────

    def save_query(self, query_id: str, query_text: str, answer: str,
                   evidence_count: int, rounds: int, query_tree: str):
        """保存查询历史"""
        self.conn.execute(
            """INSERT OR REPLACE INTO queries
               (query_id, query_text, answer, evidence_count, rounds, query_tree)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (query_id, query_text, answer, evidence_count, rounds, query_tree),
        )
        self.conn.commit()

    def get_queries(self, limit: int = 50) -> list[dict]:
        """获取查询历史"""
        rows = self.conn.execute(
            """SELECT query_id, query_text, answer, evidence_count, rounds, created_at
               FROM queries ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [
            {
                "query_id": r["query_id"],
                "query_text": r["query_text"],
                "answer": r["answer"],
                "evidence_count": r["evidence_count"],
                "rounds": r["rounds"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_query_tree(self, query_id: str) -> Optional[str]:
        """获取查询树"""
        row = self.conn.execute(
            "SELECT query_tree FROM queries WHERE query_id = ?", (query_id,)
        ).fetchone()
        return row["query_tree"] if row else None

    def count_nodes(self) -> int:
        """节点总数"""
        row = self.conn.execute("SELECT COUNT(*) FROM description_nodes").fetchone()
        return row[0]

    def get_distinct_source_files(self) -> list[dict]:
        """获取所有不同的源文件及其节点数"""
        rows = self.conn.execute(
            """SELECT source_file, COUNT(*) as node_count,
                      COUNT(CASE WHEN parent_id IS NULL THEN 1 END) as root_count
               FROM description_nodes
               WHERE source_file != ''
               GROUP BY source_file"""
        ).fetchall()
        return [
            {"source_file": r["source_file"], "node_count": r["node_count"],
             "root_count": r["root_count"]}
            for r in rows
        ]

    def close(self):
        with self._connections_lock:
            connections, self._connections = self._connections, []
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error:
                logger.debug("Error closing Description Tree SQLite connection", exc_info=True)
        self._thread_connections = threading.local()

