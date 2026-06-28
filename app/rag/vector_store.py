"""
向量存储层 —— 基于 Redis Stack (RediSearch + RedisJSON)

设计决策：
- 使用 Redis 的 FT.SEARCH + KNN 做向量近邻检索，充分利用 Redis 的内存性能
- HNSW 索引：高召回率、低延迟，适合实时检索场景
- COSINE 距离度量：对向量长度不敏感，适合不同来源的 embedding
- float32 存储：平衡精度与内存占用（相比 float64 节省一半内存）
- 连接失败时延迟初始化（lazy init），不阻塞服务启动
"""

from __future__ import annotations

import logging
import struct
from typing import List, Optional

from redis import Redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.config import settings, get_redis_stack_client
from app.models.schemas import RetrievalResult

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────

# 向量字段名
_VECTOR_FIELD = "embedding"
# 文档内容字段
_TITLE_FIELD = "title"
_CONTENT_FIELD = "content"
# Key 前缀
_KEY_PREFIX = "doc:"


def _float_list_to_bytes(vec: List[float]) -> bytes:
    """
    将 float 列表转换为 Redis 向量存储所需的 bytes。

    使用 struct.pack 打包为 float32 数组，与 Redis HNSW FLOAT32 对齐。
    """
    return struct.pack(f"{len(vec)}f", *vec)


class VectorStore:
    """
    Redis 向量存储，支持 HNSW 索引的 KNN 检索。

    使用方式：
        store = VectorStore()
        store.store("doc1", "标题", "内容", [0.1, 0.2, ...])
        results = store.search([0.1, 0.2, ...], top_k=5)
        store.delete("doc1")

    连接管理：
    - 初始化时创建 Redis 连接池
    - 如果 Redis 不可用，在首次操作时重试连接
    """

    def __init__(
        self,
        redis_client: Optional[Redis] = None,
        index_name: Optional[str] = None,
        vector_dim: Optional[int] = None,
    ) -> None:
        self._redis_client_override = redis_client
        self._index_name = index_name or "knowledge_vectors"
        self._vector_dim = vector_dim or settings.embedding_dim

        # Redis 客户端实例
        self._redis: Optional[Redis] = None
        # 索引是否已创建
        self._index_ready = False

        # 尝试初始化连接和索引
        self._ensure_connected()

    def _ensure_connected(self) -> None:
        """
        确保 Redis 连接已建立并创建索引。

        连接失败时仅记录日志，不抛异常 —— 延迟到实际操作时重试。
        """
        if self._redis is not None:
            return

        try:
            self._redis = self._redis_client_override or get_redis_stack_client()
            # 测试连接
            self._redis.ping()
            self._create_index_if_not_exists()
            logger.info("Redis 向量存储初始化成功")
        except Exception as e:
            logger.error("Redis 连接失败，将在首次操作时重试: %s", e)
            self._redis = None
            self._index_ready = False

    def ensure_index(self) -> None:
        """
        确保向量索引已创建并可正常使用。

        公开方法，供应用启动时显式调用以验证索引就绪。
        如果连接或索引尚未建立，会尝试重新连接和创建。
        """
        self._ensure_connected()
        if not self._index_ready:
            raise RuntimeError("向量索引未能成功创建，请检查 Redis Stack 连接")

    def _create_index_if_not_exists(self) -> None:
        """
        创建 RediSearch 向量索引（如果不存在）。

        索引字段：
        - title: TextField，用于标题检索
        - content: TextField，用于内容检索
        - embedding: VectorField (HNSW, FLOAT32, COSINE)
        """
        if self._redis is None:
            return

        try:
            # 检查索引是否已存在
            self._redis.ft(self._index_name).info()
            self._index_ready = True
            logger.info("向量索引 '%s' 已存在", self._index_name)
            return
        except ResponseError:
            # 索引不存在，需要创建
            pass

        try:
            # 定义索引 Schema
            schema = [
                TextField(_TITLE_FIELD),
                TextField(_CONTENT_FIELD),
                VectorField(
                    _VECTOR_FIELD,
                    algorithm="HNSW",
                    attributes={
                        "TYPE": "FLOAT32",
                        "DIM": self._vector_dim,
                        "DISTANCE_METRIC": "COSINE",
                        # HNSW 参数：EF_CONSTRUCTION 控制索引质量，M 控制连接数
                        "EF_CONSTRUCTION": 200,
                        "M": 16,
                    },
                ),
            ]

            # 索引定义：指定 Key 前缀，仅索引文档相关的 key
            definition = IndexDefinition(
                prefix=[_KEY_PREFIX],
                index_type=IndexType.HASH,
            )

            self._redis.ft(self._index_name).create_index(
                fields=schema,
                definition=definition,
            )
            self._index_ready = True
            logger.info("向量索引 '%s' 创建成功 (dim=%d)", self._index_name, self._vector_dim)
        except Exception as e:
            logger.error("创建向量索引失败: %s", e)
            raise

    # ──────────────────────────────────────────────────────────
    # 公开 API
    # ──────────────────────────────────────────────────────────

    def store(
        self,
        doc_id: str,
        title: str,
        content: str,
        embedding: List[float],
    ) -> None:
        """
        存储文档及其向量到 Redis。

        使用 HSET 将文档元数据和向量写入同一个 Hash Key。
        """
        self._ensure_connected()
        if self._redis is None:
            raise RuntimeError("Redis 连接不可用")

        key = f"{_KEY_PREFIX}{doc_id}"
        mapping = {
            _TITLE_FIELD: title.encode("utf-8"),
            _CONTENT_FIELD: content.encode("utf-8"),
            _VECTOR_FIELD: _float_list_to_bytes(embedding),
        }
        self._redis.hset(key, mapping=mapping)
        logger.debug("文档已存储: %s (向量维度: %d)", doc_id, len(embedding))

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        """
        KNN 向量近邻检索。

        使用 FT.SEARCH 的 KNN 语法：
        "*=>[KNN {top_k} @embedding $query_vec AS score]"

        返回按向量距离排序的结果列表。
        COSINE 距离 -> 相似度转换：score = 1 - distance
        """
        self._ensure_connected()
        if self._redis is None:
            logger.error("Redis 连接不可用，向量检索跳过")
            return []

        try:
            query_vec = _float_list_to_bytes(query_embedding)

            # 构建 KNN 查询
            query_str = f"*=>[KNN {top_k} @{_VECTOR_FIELD} $query_vec AS score]"
            query = (
                Query(query_str)
                .return_fields(_TITLE_FIELD, _CONTENT_FIELD, "score")
                .dialect(2)  # 使用 dialect 2 支持 KNN 语法
            )

            results = self._redis.ft(self._index_name).search(
                query,
                query_params={"query_vec": query_vec},
            )

            retrieval_results: List[RetrievalResult] = []
            for doc in results.docs:
                # 从 key 中提取 doc_id
                doc_key = doc.id if hasattr(doc, "id") else ""
                doc_id = doc_key.replace(_KEY_PREFIX, "") if doc_key.startswith(_KEY_PREFIX) else doc_key

                # Redis COSINE 返回距离值，转换为相似度分数
                # 距离范围 [0, 2]，相似度 = 1 - distance/2
                raw_score = float(getattr(doc, "score", 0))
                vector_score = max(0.0, 1.0 - raw_score / 2.0)

                # 解码文本字段
                title = self._decode_field(doc, _TITLE_FIELD)
                content_text = self._decode_field(doc, _CONTENT_FIELD)

                retrieval_results.append(
                    RetrievalResult(
                        doc_id=doc_id,
                        title=title,
                        content=content_text,
                        vector_score=vector_score,
                    )
                )

            logger.info("向量检索返回 %d 条结果", len(retrieval_results))
            return retrieval_results

        except Exception as e:
            logger.error("向量检索失败: %s", e)
            return []

    def delete(self, doc_id: str) -> bool:
        """
        删除指定文档。

        返回 True 表示成功删除，False 表示文档不存在。
        """
        self._ensure_connected()
        if self._redis is None:
            raise RuntimeError("Redis 连接不可用")

        key = f"{_KEY_PREFIX}{doc_id}"
        deleted = self._redis.delete(key)
        logger.debug("文档删除: %s (结果: %s)", doc_id, bool(deleted))
        return bool(deleted)

    # ──────────────────────────────────────────────────────────
    # 内部辅助
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _decode_field(doc: object, field_name: str) -> str:
        """安全解码文档字段为字符串"""
        value = getattr(doc, field_name, "")
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value) if value else ""
