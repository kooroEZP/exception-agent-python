"""
BM25 关键词检索评分器（从零实现）

设计决策：
- 不依赖外部 BM25 库（如 rank_bm25），避免引入额外依赖
- 使用 threading.Lock 保证线程安全，支持并发读写
- 倒排索引 + 文档长度缓存，检索时间复杂度 O(query_terms)
- IDF 使用 BM25 标准公式：log((N - n + 0.5) / (n + 0.5) + 1)
- 分词策略：按空白和标点拆分，转小写，过滤停用词和单字符
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 停用词表（英文 + 常见编程关键词噪声）
# ──────────────────────────────────────────────────────────────

_STOP_WORDS = frozenset({
    # 英文常见停用词
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "am", "if", "or", "as", "of", "at", "by", "for",
    "with", "about", "against", "between", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "then", "once",
    "and", "but", "not", "no", "nor", "so", "too", "very",
    # 编程噪声词
    "at", "new", "return", "void", "public", "private", "protected",
    "static", "final", "class", "interface", "import", "package",
})

# 分词正则：按非字母数字字符拆分
_TOKENIZE_PATTERN = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff]+")


def _tokenize(text: str) -> List[str]:
    """
    将文本拆分为 token 列表。

    策略：
    - 按空白和标点符号拆分
    - 统一转小写
    - 过滤停用词和长度 <= 1 的 token（减少噪声）
    """
    raw_tokens = _TOKENIZE_PATTERN.split(text.lower())
    return [t for t in raw_tokens if len(t) > 1 and t not in _STOP_WORDS]


class BM25Scorer:
    """
    BM25 评分器，支持增量添加/删除文档。

    线程安全：所有公开方法均使用内部锁保护。
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        """
        参数：
            k1: 词频饱和参数，控制 TF 的饱和速度（1.2 是常用默认值）
            b:  文档长度归一化参数，0 表示不归一化，1 表示完全归一化
        """
        self._k1 = k1
        self._b = b

        # ── 核心数据结构 ──
        # doc_id -> 文档 token 列表
        self._docs: Dict[str, List[str]] = {}
        # doc_id -> 文档长度（token 数）
        self._doc_lens: Dict[str, int] = {}
        # term -> 包含该 term 的 doc_id 集合（倒排索引）
        self._inverted_index: Dict[str, set] = defaultdict(set)
        # term -> 在每个文档中的词频 {doc_id: count}
        self._term_freqs: Dict[str, Dict[str, int]] = defaultdict(dict)

        # 平均文档长度（用于 BM25 长度归一化）
        self._avg_dl: float = 0.0

        # 线程锁
        self._lock = threading.Lock()

    @property
    def doc_count(self) -> int:
        """当前索引中的文档数量"""
        with self._lock:
            return len(self._docs)

    def add_document(self, doc_id: str, content: str) -> None:
        """
        添加文档到索引。

        如果 doc_id 已存在，先移除旧版本再添加。
        """
        tokens = _tokenize(content)
        if not tokens:
            logger.warning("文档 %s 分词后为空，跳过索引", doc_id)
            return

        with self._lock:
            # 幂等性：如果已存在则先移除
            if doc_id in self._docs:
                self._remove_document_unlocked(doc_id)

            self._docs[doc_id] = tokens
            self._doc_lens[doc_id] = len(tokens)

            # 更新倒排索引和词频
            for token in tokens:
                self._inverted_index[token].add(doc_id)
                self._term_freqs[token][doc_id] = (
                    self._term_freqs[token].get(doc_id, 0) + 1
                )

            # 重新计算平均文档长度
            self._recalc_avg_dl()

    def remove_document(self, doc_id: str) -> bool:
        """
        从索引中移除文档。

        返回 True 表示成功移除，False 表示 doc_id 不存在。
        """
        with self._lock:
            if doc_id not in self._docs:
                return False
            self._remove_document_unlocked(doc_id)
            self._recalc_avg_dl()
            return True

    def search(self, query: str, top_k: int = 10) -> Dict[str, float]:
        """
        BM25 检索，返回 {doc_id: score} 按分数降序排列。

        BM25 公式：
            score(D, Q) = sum over q_i in Q:
                IDF(q_i) * (f(q_i,D) * (k1+1)) / (f(q_i,D) + k1*(1 - b + b*|D|/avgdl))

        其中 IDF(q_i) = log((N - n + 0.5) / (n + 0.5) + 1)
        """
        query_tokens = _tokenize(query)
        if not query_tokens:
            return {}

        with self._lock:
            if not self._docs:
                return {}

            n_docs = len(self._docs)
            scores: Dict[str, float] = defaultdict(float)

            for token in query_tokens:
                # 跳过索引中不存在的 term
                if token not in self._inverted_index:
                    continue

                # 计算 IDF
                doc_freq = len(self._inverted_index[token])
                idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

                # 对包含该 term 的每个文档计算得分贡献
                for doc_id in self._inverted_index[token]:
                    tf = self._term_freqs[token].get(doc_id, 0)
                    dl = self._doc_lens.get(doc_id, 1)

                    # BM25 TF 归一化
                    numerator = tf * (self._k1 + 1)
                    denominator = tf + self._k1 * (
                        1 - self._b + self._b * dl / max(self._avg_dl, 1.0)
                    )
                    scores[doc_id] += idf * (numerator / max(denominator, 1e-10))

            # 按分数降序排列，取 top_k
            sorted_results = sorted(
                scores.items(), key=lambda x: x[1], reverse=True
            )[:top_k]

            return dict(sorted_results)

    # ──────────────────────────────────────────────────────────
    # 内部辅助方法（调用时需持有锁）
    # ──────────────────────────────────────────────────────────

    def _remove_document_unlocked(self, doc_id: str) -> None:
        """移除文档的内部实现，不获取锁"""
        tokens = self._docs.pop(doc_id, [])
        self._doc_lens.pop(doc_id, None)

        for token in set(tokens):
            # 从倒排索引中移除
            self._inverted_index[token].discard(doc_id)
            if not self._inverted_index[token]:
                del self._inverted_index[token]
            # 从词频表中移除
            self._term_freqs[token].pop(doc_id, None)
            if not self._term_freqs[token]:
                del self._term_freqs[token]

    def _recalc_avg_dl(self) -> None:
        """重新计算平均文档长度"""
        if self._doc_lens:
            self._avg_dl = sum(self._doc_lens.values()) / len(self._doc_lens)
        else:
            self._avg_dl = 0.0
