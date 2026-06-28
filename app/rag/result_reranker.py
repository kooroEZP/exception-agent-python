"""
检索结果重排序器

设计决策：
- 在混合检索（BM25 + 向量）之后做二次精排，提升最终结果质量
- 三维评分增强：
  1. 内容相关性（query term 命中率）—— 衡量文本层面的匹配程度
  2. 代码块加成（包含代码片段）—— 异常诊断场景中代码比纯文本更有价值
  3. 异常类名加成（包含 Java 异常类名）—— 直接关联异常类型的文档更有诊断参考价值
- 公式：final_score = original_score * (1 + relevance*0.3 + code_bonus*0.15 + exception_bonus*0.15)
- 乘法而非加法：保证基础分高的文档在加成后仍然领先，避免低分文档因加成逆袭
"""

from __future__ import annotations

import logging
import re
from typing import List, Set

from app.models.schemas import RetrievalResult

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 正则预编译
# ──────────────────────────────────────────────────────────────

# Java 异常类名模式：包名 + 以 Exception/Error/Throwable/Failure 结尾的类名
_EXCEPTION_CLASS_PATTERN = re.compile(
    r"[\w.]+(?:Exception|Error|Throwable|Failure)"
)

# 代码块标记（Markdown 围栏代码块 或 常见代码特征）
_CODE_BLOCK_PATTERN = re.compile(
    r"(?:```[a-zA-Z]*\n)|(?:\b(?:public|private|protected|class|interface|throws|import)\s+\w+)"
)

# 分词正则（与 BM25 保持一致）
_TOKENIZE_PATTERN = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff]+")


def _extract_query_terms(query: str) -> Set[str]:
    """
    从查询文本中提取有意义的关键词集合。

    过滤规则：
    - 转小写
    - 过滤长度 <= 1 的 token
    - 保留所有非停用词的 token（此处不做严格停用词过滤，因为查询通常很短）
    """
    tokens = _TOKENIZE_PATTERN.split(query.lower())
    return {t for t in tokens if len(t) > 1}


def _extract_exception_names(text: str) -> Set[str]:
    """从文本中提取所有 Java 异常类名"""
    matches = _EXCEPTION_CLASS_PATTERN.findall(text)
    return set(matches)


class ResultReranker:
    """
    检索结果重排序器。

    使用方式：
        reranker = ResultReranker()
        reranked = reranker.rerank("查询文本", results, top_k=5)

    无状态设计，线程安全。
    """

    def __init__(
        self,
        relevance_weight: float = 0.3,
        code_bonus_weight: float = 0.15,
        exception_bonus_weight: float = 0.15,
    ) -> None:
        """
        参数：
            relevance_weight: 内容相关性权重
            code_bonus_weight: 代码块加成权重
            exception_bonus_weight: 异常类名加成权重
        """
        self._relevance_w = relevance_weight
        self._code_w = code_bonus_weight
        self._exception_w = exception_bonus_weight

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        """
        对检索结果进行重排序。

        评分公式：
            final_score = original_score * (1
                + relevance * relevance_weight
                + code_bonus * code_bonus_weight
                + exception_bonus * exception_bonus_weight
            )

        其中：
        - relevance: query 关键词在文档中的命中率 [0, 1]
        - code_bonus: 文档是否包含代码块 {0, 1}
        - exception_bonus: 文档是否包含查询中的异常类名 {0, 1}

        返回按 final_score 降序排列的 top_k 结果。
        """
        if not results:
            return []

        # ── 预计算查询特征 ──
        query_terms = _extract_query_terms(query)
        query_exceptions = _extract_exception_names(query)

        reranked: List[RetrievalResult] = []

        for result in results:
            # 基础分 = 融合得分（假设已在 hybrid_retriever 中计算）
            # 这里使用 keyword_score 和 vector_score 的加权和作为基础分
            base_score = 0.3 * result.keyword_score + 0.7 * result.vector_score

            # 合并标题和内容用于评分
            full_text = f"{result.title} {result.content}"
            full_text_lower = full_text.lower()

            # ── 维度1: 内容相关性 ──
            relevance = self._compute_relevance(query_terms, full_text_lower)

            # ── 维度2: 代码块加成 ──
            code_bonus = 1.0 if _CODE_BLOCK_PATTERN.search(full_text) else 0.0

            # ── 维度3: 异常类名加成 ──
            exception_bonus = self._compute_exception_bonus(
                query_exceptions, full_text
            )

            # ── 综合得分 ──
            final_score = base_score * (
                1.0
                + relevance * self._relevance_w
                + code_bonus * self._code_w
                + exception_bonus * self._exception_w
            )

            # 复制结果并更新分数（不修改原始对象）
            reranked_result = result.model_copy(
                update={
                    "keyword_score": final_score,  # 将最终分数写入 keyword_score 供下游使用
                    "vector_score": base_score,     # 保留原始基础分
                }
            )
            reranked.append(reranked_result)

        # 按最终分数降序排列
        reranked.sort(key=lambda r: r.keyword_score, reverse=True)

        # 取 top_k
        result_list = reranked[:top_k]
        logger.info(
            "重排序完成: 输入 %d 条, 输出 top %d",
            len(results), len(result_list),
        )
        return result_list

    # ──────────────────────────────────────────────────────────
    # 内部评分方法
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _compute_relevance(query_terms: Set[str], doc_text_lower: str) -> float:
        """
        计算查询关键词在文档中的命中率。

        命中率 = 命中的 query term 数 / 总 query term 数

        返回 [0, 1] 区间的浮点数。
        """
        if not query_terms:
            return 0.0

        hit_count = sum(1 for term in query_terms if term in doc_text_lower)
        return hit_count / len(query_terms)

    @staticmethod
    def _compute_exception_bonus(
        query_exceptions: Set[str], doc_text: str
    ) -> float:
        """
        计算异常类名加成。

        如果文档中包含查询中出现的任意异常类名，返回 1.0；否则返回 0.0。

        设计考量：异常类名是强信号 —— 文档中直接提到同一个异常类
        意味着高度相关，因此采用二值判定而非比例。
        """
        if not query_exceptions:
            return 0.0

        doc_exceptions = _extract_exception_names(doc_text)

        # 检查是否有交集
        if query_exceptions & doc_exceptions:
            return 1.0
        return 0.0
