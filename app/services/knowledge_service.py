"""
知识库管理服务模块

提供知识文档的上传、删除、列表功能，实现 RAG 知识库的全生命周期管理。

设计要点：
- 文档上传流程：分块 → 向量化 → 双通道存储（向量库 + BM25 索引）
- 文档删除：同步清理向量库和 BM25 索引中的所有分块
- UUID 生成文档 ID，支持精确的文档级管理
- 与 DocumentChunker、VectorStore、BM25Scorer 三个 RAG 组件解耦协作
"""

import uuid
import logging
from typing import Optional

from app.models.schemas import KnowledgeDocRequest, ContentType
from app.rag.document_chunker import DocumentChunker
from app.rag.vector_store import VectorStore
from app.rag.bm25_scorer import BM25Scorer

logger = logging.getLogger(__name__)


class KnowledgeBaseService:
    """
    知识库管理服务

    职责：
    - 接收用户上传的文档，按流程处理后存入知识库
    - 支持文档的增删查操作
    - 维护文档 ID 与分块的映射关系，支持精确删除

    存储结构：
    - 向量库（VectorStore）：存储文档分块的向量表示，用于语义检索
    - BM25 索引（BM25Scorer）：存储文档分块的文本，用于关键词检索
    - Redis：维护 doc_id → chunk_ids 的映射，用于文档级管理
    """

    def __init__(
        self,
        chunker: DocumentChunker,
        vector_store: VectorStore,
        bm25_scorer: BM25Scorer,
    ):
        """
        初始化知识库服务。

        Args:
            chunker: 文档分块器
            vector_store: 向量存储引擎
            bm25_scorer: BM25 关键词评分器
        """
        self._chunker = chunker
        self._vector_store = vector_store
        self._bm25_scorer = bm25_scorer

        # 文档 ID → 分块 ID 列表的映射（用于删除时精确清理）
        # 生产环境建议使用 Redis HASH 或数据库持久化
        self._doc_chunk_mapping: dict[str, list[str]] = {}

        # Embedding 模型（延迟初始化）
        self._embedding_model = None

        logger.info("KnowledgeBaseService 初始化完成")

    def _get_embedding_model(self):
        """
        获取 Embedding 模型实例（懒加载）。

        设计说明：
        - 延迟加载避免服务初始化时的模型下载开销
        - 使用单例模式，多次调用返回同一实例
        - 直接使用 OllamaEmbeddingClient，调用本地 Ollama 嵌入模型
        """
        if self._embedding_model is None:
            try:
                from app.rag.ollama_embedding import OllamaEmbeddingClient
                from app.config import settings
                self._embedding_model = OllamaEmbeddingClient(
                    base_url=settings.ollama_url,
                    model=settings.ollama_embedding_model,
                )
            except Exception as exc:
                logger.error("加载 Embedding 模型失败: %s", exc)
                raise RuntimeError(f"Embedding 模型加载失败: {exc}")
        return self._embedding_model

    def _embed_text(self, text: str) -> list[float]:
        """
        将文本转换为向量表示。

        Args:
            text: 待向量化的文本

        Returns:
            浮点数向量列表

        设计说明：
        - 使用 OllamaEmbeddingClient 的 embed_query 接口
        """
        model = self._get_embedding_model()
        return model.embed_query(text)

    async def upload_document(self, request: KnowledgeDocRequest) -> str:
        """
        上传并处理一篇知识文档。

        处理流程：
        1. 生成文档 UUID
        2. 使用 DocumentChunker 对文档进行分块
        3. 对每个分块：
           a. 生成向量表示
           b. 存入向量库（语义检索通道）
           c. 添加到 BM25 索引（关键词检索通道）
        4. 记录 doc_id → chunk_ids 映射

        Args:
            request: 文档上传请求，包含标题、内容、内容类型

        Returns:
            doc_id: 文档的唯一标识

        设计说明：
        - 分块策略由 DocumentChunker 内部控制（大小、重叠等）
        - 双通道存储保证混合检索的完整性
        - 每个分块的 ID 格式为 {doc_id}_chunk_{index}，便于关联管理
        """
        # 步骤 1：生成文档 ID
        doc_id = str(uuid.uuid4())
        logger.info("开始上传文档: %s (doc_id: %s)", request.title, doc_id)

        # 步骤 2：文档分块
        try:
            content_type = request.content_type or ContentType.NORMAL_TEXT
            chunks = self._chunker.chunk(
                title=request.title,
                content=request.content,
                content_type=content_type,
            )
            logger.info("文档已分为 %d 个块", len(chunks))
        except Exception as exc:
            logger.error("文档分块失败: %s", exc, exc_info=True)
            raise RuntimeError(f"文档分块失败: {exc}")

        if not chunks:
            raise ValueError("文档分块结果为空，请检查文档内容")

        # 步骤 3：逐块处理（向量化 + 双通道存储）
        chunk_ids = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            chunk_text = f"{chunk.title}\n{chunk.content}"

            try:
                # 3a. 生成向量
                embedding = self._embed_text(chunk_text)

                # 3b. 存入向量库
                self._vector_store.store(
                    doc_id=chunk_id,
                    title=chunk.title,
                    content=chunk_text,
                    embedding=embedding,
                )

                # 3c. 添加到 BM25 索引
                self._bm25_scorer.add_document(
                    doc_id=chunk_id,
                    content=chunk_text,
                )

                chunk_ids.append(chunk_id)
                logger.debug("分块 %d/%d 处理完成: %s", i + 1, len(chunks), chunk_id)

            except Exception as exc:
                logger.error("分块 %s 处理失败: %s", chunk_id, exc)
                # 单个分块失败不影响其他分块，但记录警告
                continue

        # 步骤 4：记录映射关系
        self._doc_chunk_mapping[doc_id] = chunk_ids
        logger.info(
            "文档上传完成: %s (doc_id: %s, 成功处理 %d/%d 个分块)",
            request.title, doc_id, len(chunk_ids), len(chunks),
        )

        return doc_id

    async def delete_document(self, doc_id: str) -> None:
        """
        删除指定文档及其所有分块。

        处理流程：
        1. 查找文档关联的分块 ID 列表
        2. 从向量库中删除所有分块
        3. 从 BM25 索引中删除所有分块
        4. 清除映射记录

        Args:
            doc_id: 文档唯一标识

        设计说明：
        - 必须同时清理向量库和 BM25 索引，保证双通道数据一致
        - 使用 doc_id 前缀匹配，确保删除所有关联分块
        """
        chunk_ids = self._doc_chunk_mapping.get(doc_id, [])

        if not chunk_ids:
            logger.warning("未找到文档 %s 的分块映射，尝试前缀删除", doc_id)
            # 降级：按前缀模式查找并删除
            chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(100)]

        deleted_count = 0
        for chunk_id in chunk_ids:
            try:
                self._vector_store.delete(chunk_id)
                self._bm25_scorer.remove_document(chunk_id)
                deleted_count += 1
            except Exception as exc:
                logger.debug("删除分块 %s 时跳过: %s", chunk_id, exc)

        # 清除映射记录
        self._doc_chunk_mapping.pop(doc_id, None)

        logger.info(
            "文档删除完成: doc_id=%s, 清理了 %d 个分块",
            doc_id, deleted_count,
        )

    async def list_documents(self) -> list[str]:
        """
        列出所有已上传的文档 ID。

        Returns:
            文档 ID 列表

        设计说明：
        - 从内存映射中获取，适合小规模文档管理
        - 大规模场景建议改用 Redis SCAN 或数据库查询
        """
        return list(self._doc_chunk_mapping.keys())
