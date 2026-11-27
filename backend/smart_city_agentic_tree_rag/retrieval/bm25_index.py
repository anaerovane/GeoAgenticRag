"""
BM25 稀疏文本索引 — 改进版

支持:
- jieba 中文分词
- 停用词过滤
- TF-IDF 权重提升 (关键词加权)
- 增量插入 + 删除 + 持久化
"""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict, Counter
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# 中文 + 英文停用词
STOPWORDS = set(
    "的 了 在 是 和 与 或 有 个 为 这 那 我 你 他 她 它 们 到 从 对 但 而 就 让 都 也 很 着 起 去 能 会 把 被 比 等 之 其 此 及 该 每 某 些 以及 但是 而且 或者 因为 所以 如果 虽然 可以 应该 需要 进行 通过 使用 提供 包含 包括 相关 关于 根据 按照 对于 关于 其中 其他 所有 一些 一定 一样 一般 这种 那种 什么 怎么 如何 哪个 哪里 多少 几 样 等 等等"
    .split()
    + [
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above", "below",
        "between", "out", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "both",
        "each", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "just",
        "because", "but", "and", "or", "if", "while", "about", "up", "down",
        "it", "its", "he", "she", "they", "we", "you", "i", "me", "my", "we",
        "our", "your", "his", "her", "their", "what", "which", "who", "whom",
        "these", "those", "am", "this", "that",
    ]
)


class BM25Index:
    """BM25 稀疏检索索引 — 改进版"""

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 persist_path: Optional[str] = None,
                 stopwords: Optional[set] = None):
        self.k1 = k1
        self.b = b
        self.persist_path = Path(persist_path) if persist_path else None
        self._stopwords = stopwords or STOPWORDS
        try:
            import jieba
        except ImportError as exc:
            raise RuntimeError("BM25 requires jieba; install the declared runtime dependency.") from exc
        self._jieba = jieba

        self._docs: dict[str, list[str]] = {}  # node_id -> tokenized words
        self._doc_freq: Counter = Counter()    # term -> number of docs containing it
        self._doc_count = 0
        self._avg_doc_len = 0.0
        self._total_len = 0  # 缓存总长度

    def _tokenize(self, text: str) -> list[str]:
        """分词: jieba 中文 + 英文数字提取 + 停用词过滤"""
        text = text.lower()

        # 提取中文词块和英文数字
        tokens = re.findall(r'[一-鿿]+|[a-z][a-z0-9]*|[0-9]+', text)

        result = []
        for token in tokens:
            if re.match(r'^[一-鿿]+$', token):
                # 中文: jieba 分词
                words = self._jieba.lcut(token)
                result.extend(w for w in words if w not in self._stopwords and len(w) > 1)
            else:
                # 英文/数字
                if token not in self._stopwords and len(token) > 1:
                    result.append(token)

        return result

    def add(self, node_id: str, text: str):
        """添加文档"""
        if node_id in self._docs:
            raise ValueError(f"Duplicate BM25 node ID: {node_id!r}.")
        tokens = self._tokenize(text)
        if not tokens:
            raise ValueError(f"BM25 document {node_id!r} produced no tokens; refusing incomplete indexing.")

        self._docs[node_id] = tokens

        # 更新文档频率
        unique_terms = set(tokens)
        for term in unique_terms:
            self._doc_freq[term] += 1

        self._doc_count += 1
        self._total_len += len(tokens)
        self._avg_doc_len = self._total_len / self._doc_count

    def search(self, query: str, top_k: int = 10,
               allowed_ids: Optional[set[str]] = None) -> list[tuple[str, float]]:
        """BM25 检索"""
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = defaultdict(float)
        N = self._doc_count
        avgdl = self._avg_doc_len if self._avg_doc_len > 0 else 1.0

        for term in query_tokens:
            df = self._doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

            for node_id, doc_tokens in self._docs.items():
                if allowed_ids is not None and node_id not in allowed_ids:
                    continue
                tf = doc_tokens.count(term)
                if tf == 0:
                    continue
                doc_len = len(doc_tokens)
                score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl))
                scores[node_id] += score

        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(node_id, score) for node_id, score in sorted_results]

    def remove(self, node_id: str):
        """删除文档"""
        if node_id in self._docs:
            tokens = self._docs[node_id]
            unique_terms = set(tokens)
            for term in unique_terms:
                self._doc_freq[term] -= 1
                if self._doc_freq[term] <= 0:
                    del self._doc_freq[term]
            self._total_len -= len(tokens)
            del self._docs[node_id]
            self._doc_count -= 1
            if self._doc_count > 0:
                self._avg_doc_len = self._total_len / self._doc_count

    def save(self):
        """持久化"""
        if self.persist_path is not None:
            import pickle
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "docs": self._docs,
                "doc_freq": self._doc_freq,
                "doc_count": self._doc_count,
                "avg_doc_len": self._avg_doc_len,
                "total_len": self._total_len,
            }
            with open(self.persist_path, "wb") as f:
                pickle.dump(data, f)
            logger.info(f"BM25Index saved: {self.persist_path}")

    def load(self):
        """加载"""
        if self.persist_path is None:
            raise RuntimeError("Cannot load BM25 index without a configured persistence path.")
        if not self.persist_path.exists():
            raise FileNotFoundError(f"Required BM25 index is missing: {self.persist_path}")
        import pickle
        with open(self.persist_path, "rb") as f:
            data = pickle.load(f)
        required = {"docs", "doc_freq", "doc_count", "avg_doc_len", "total_len"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"BM25 index metadata is incomplete: {sorted(missing)}")
        self._docs = data["docs"]
        self._doc_freq = data["doc_freq"]
        self._doc_count = data["doc_count"]
        self._avg_doc_len = data["avg_doc_len"]
        self._total_len = data["total_len"]
        if self._doc_count != len(self._docs):
            raise ValueError("BM25 document count does not match persisted documents.")
        if any(not tokens for tokens in self._docs.values()):
            raise ValueError("BM25 persisted index contains a document with no tokens.")
        logger.info(f"BM25Index loaded: {self.persist_path}")

    @property
    def size(self) -> int:
        return self._doc_count

    @property
    def vocab_size(self) -> int:
        return len(self._doc_freq)

