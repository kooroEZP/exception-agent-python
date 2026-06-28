"""
混合检索器 —— BM25 关键词 + 向量语义双路融合

设计决策：
- 双路检索互补：BM25 擅长精确匹配（异常类名、方法名），向量检索擅长语义匹配
- Min-Max 归一化：消除两路分数量纲差异，使融合权重有意义
- 加权融合默认 0.3:0.7：语义匹配在异常诊断场景中通常更可靠
- 优雅降级：任一路失败时自动降级为单路检索，不阻塞整体流程
- Embedding 调用通过本地 Ollama 服务完成，无需 API Key
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from app.config import settings
from app.models.schemas import RetrievalResult
from app.rag.bm25_scorer import BM25Scorer

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Embedding 封装（延迟导入，使用 Ollama 本地服务）
# ──────────────────────────────────────────────────────────────


class _EmbeddingClient:
    """
    嵌入向量客户端（使用 Ollama）。

    延迟初始化：首次调用时才创建 client，避免模块导入时就报错。
    通过本地 Ollama 服务调用嵌入模型，无需 API Key。
    """

    def __init__(self) -> None:
        self._client = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        from app.rag.ollama_embedding import OllamaEmbeddingClient
        self._client = OllamaEmbeddingClient(
            base_url=settings.ollama_url,
            model=settings.ollama_embedding_model,
        )

    def embed(self, text: str) -> List[float]:
        """
        将文本转换为向量 embedding。

        失败时返回空列表，由调用方决定是否降级。
        """
        try:
            self._ensure_client()
            return self._client.embed_query(text)
        except Exception as e:
            logger.error("Embedding 调用失败: %s", e)
            return []


# ──────────────────────────────────────────────────────────────
# 归一化工具
# ──────────────────────────────────────────────────────────────


def _min_max_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """
    Min-Max 归一化：将分数映射到 [0, 1] 区间。

    特殊情况处理：
    - 所有分数相同 -> 统一映射为 1.0（都是等价的）
    - 空输入 -> 返回空字典
    """
    if not scores:
        return {}

    values = list(scores.values())
    min_val = min(values)
    max_val = max(values)

    if max_val - min_val < 1e-10:
        # 所有分数几乎相同
        return {k: 1.0 for k in scores}

    return {
        k: (v - min_val) / (max_val - min_val)
        for k, v in scores.items()
    }


# ──────────────────────────────────────────────────────────────
# 混合检索器主体
# ──────────────────────────────────────────────────────────────


class HybridRetriever:
    """
    BM25 + 向量双路混合检索器。

    使用方式：
        retriever = HybridRetriever()
        # 先添加文档到 BM25 索引
        retriever.add_bm25_document("doc1", "文档内容")
        # 执行检索
        results = retriever.retrieve("查询文本", top_k=5)

    架构说明：
    - BM25 索引维护在内存中（BM25Scorer 实例）
    - 向量索引维护在 Redis 中（VectorStore 实例）
    - 检索时两路独立执行，结果按 doc_id 合并
    """

    def __init__(
        self,
        bm25_scorer: Optional[BM25Scorer] = None,
        vector_store=None,
        embedding_client: Optional[_EmbeddingClient] = None,
        kw_weight: Optional[float] = None,
        vec_weight: Optional[float] = None,
    ) -> None:
        """
        参数：
            bm25_scorer: BM25 评分器实例，None 则自动创建
            vector_store: VectorStore 实例，None 表示不使用向量检索
            embedding_client: Embedding 客户端，None 则自动创建
            kw_weight: 关键词权重（默认从配置读取）
            vec_weight: 向量权重（默认从配置读取）
        """
        self._bm25 = bm25_scorer or BM25Scorer()
        self._vector_store = vector_store
        self._embedding = embedding_client or _EmbeddingClient()
        self._kw_weight = kw_weight if kw_weight is not None else settings.rag_keyword_weight
        self._vec_weight = vec_weight if vec_weight is not None else settings.rag_vector_weight

    def add_bm25_document(self, doc_id: str, content: str) -> None:
        """向 BM25 索引添加文档"""
        self._bm25.add_document(doc_id, content)

    def remove_bm25_document(self, doc_id: str) -> bool:
        """从 BM25 索引移除文档"""
        return self._bm25.remove_document(doc_id)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        """
        双路检索并融合结果。

        执行流程：
        1. BM25 关键词检索 → 获取 {doc_id: keyword_score}
        2. 查询向量化 → Embedding API
        3. 向量 KNN 检索 → 获取 [RetrievalResult with vector_score]
        4. 按 doc_id 合并两路结果
        5. Min-Max 归一化
        6. 加权融合 → 排序 → 返回 top_k

        优雅降级：
        - BM25 无结果 → 仅用向量结果
        - 向量检索失败 → 仅用 BM25 结果
        - 两路都失败 → 返回空列表
        """
        # ── 第一步：BM25 检索 ──
        bm25_scores: Dict[str, float] = {}
        try:
            bm25_scores = self._bm25.search(query, top_k=top_k * 3)
            logger.debug("BM25 检索返回 %d 条结果", len(bm25_scores))
        except Exception as e:
            logger.error("BM25 检索失败，降级为单路向量检索: %s", e)

        # ── 第二步：向量检索 ──
        vector_results: Dict[str, RetrievalResult] = {}
        try:
            if self._vector_store is not None:
                query_embedding = self._embedding.embed(query)
                if query_embedding:
                    vec_list = self._vector_store.search(query_embedding, top_k=top_k * 3)
                    vector_results = {r.doc_id: r for r in vec_list}
                    logger.debug("向量检索返回 %d 条结果", len(vector_results))
                else:
                    logger.warning("Embedding 返回空向量，跳过向量检索")
        except Exception as e:
            logger.error("向量检索失败，降级为单路 BM25 检索: %s", e)

        # ── 第三步：合并 & 归一化 ──
        if not bm25_scores and not vector_results:
            logger.warning("双路检索均无结果")
            return []

        # 收集所有出现的 doc_id
        all_doc_ids = set(bm25_scores.keys()) | set(vector_results.keys())

        # 提取向量分数
        vector_scores = {
            doc_id: result.vector_score
            for doc_id, result in vector_results.items()
        }

        # Min-Max 归一化
        norm_kw = _min_max_normalize(bm25_scores)
        norm_vec = _min_max_normalize(vector_scores)

        # ── 第四步：加权融合 ──
        # 动态调整权重：如果某一路无结果，将全部权重分配给另一路
        effective_kw = self._kw_weight
        effective_vec = self._vec_weight

        if not norm_kw and norm_vec:
            effective_kw = 0.0
            effective_vec = 1.0
        elif norm_kw and not norm_vec:
            effective_kw = 1.0
            effective_vec = 0.0

        merged: List[RetrievalResult] = []

        for doc_id in all_doc_ids:
            kw_score = norm_kw.get(doc_id, 0.0)
            vec_score = norm_vec.get(doc_id, 0.0)

            # 获取文档内容（优先从向量结果中取，因为包含 title/content）
            title = ""
            content = ""
            if doc_id in vector_results:
                title = vector_results[doc_id].title
                content = vector_results[doc_id].content

            merged.append(
                RetrievalResult(
                    doc_id=doc_id,
                    title=title,
                    content=content,
                    keyword_score=kw_score,
                    vector_score=vec_score,
                )
            )

        # 按融合得分排序
        merged.sort(
            key=lambda r: r.compute_fusion_score(effective_kw, effective_vec),
            reverse=True,
        )

        # 返回 top_k
        result = merged[:top_k]
        logger.info(
            "混合检索完成: 融合 %d 条结果, 返回 top %d (kw_weight=%.2f, vec_weight=%.2f)",
            len(merged), len(result), effective_kw, effective_vec,
        )
        return result
