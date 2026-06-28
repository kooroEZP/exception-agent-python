"""
会话记忆服务模块

基于 Redis 实现的 LangChain 聊天消息历史管理。

设计要点：
- 实现 BaseChatMessageHistory 接口，与 LangChain 生态无缝集成
- 双层截断策略：消息数量 + Token 总量，防止上下文窗口溢出
- 使用 tiktoken 精确估算 Token 数，降级为字符比例估算
- 支持 TTL 自动过期，避免 Redis 内存无限增长
- 线程安全的消息序列化/反序列化
"""

import json
import time
import logging
from typing import List, Optional, Sequence

import redis
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ChatMessage,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token 估算工具
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """
    估算文本的 Token 数量。

    设计说明：
    - 优先使用 tiktoken（OpenAI 官方分词器）精确计算
    - 如果 tiktoken 不可用，使用经验公式估算：
      - 中文约 1.5 token/字符
      - 英文约 0.25 token/字符（4 字符 ≈ 1 token）
    - 混合文本取加权平均
    """
    if not text:
        return 0

    # 尝试使用 tiktoken 精确计算
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model("gpt-4")
        return len(encoding.encode(text))
    except (ImportError, Exception):
        pass

    # 降级：基于字符统计的启发式估算
    chinese_chars = sum(
        1 for c in text if '\u4e00' <= c <= '\u9fff'
    )
    other_chars = len(text) - chinese_chars
    # 中文每字符约 1.5 token，英文每 4 字符约 1 token
    estimated = int(chinese_chars * 1.5 + other_chars * 0.25)
    return max(estimated, 1)


# ---------------------------------------------------------------------------
# 消息序列化/反序列化
# ---------------------------------------------------------------------------

def _serialize_message(message: BaseMessage) -> str:
    """将 LangChain 消息序列化为 JSON 字符串，便于 Redis 存储"""
    msg_type = type(message).__name__
    return json.dumps(
        {"type": msg_type, "content": message.content},
        ensure_ascii=False,
    )


def _deserialize_message(data: str) -> Optional[BaseMessage]:
    """将 JSON 字符串反序列化为 LangChain 消息对象"""
    try:
        obj = json.loads(data)
        msg_type = obj.get("type", "")
        content = obj.get("content", "")

        type_map = {
            "HumanMessage": HumanMessage,
            "AIMessage": AIMessage,
            "SystemMessage": SystemMessage,
            "ChatMessage": ChatMessage,
        }

        msg_cls = type_map.get(msg_type)
        if msg_cls:
            return msg_cls(content=content)

        logger.warning("未知消息类型: %s，跳过反序列化", msg_type)
        return None
    except (json.JSONDecodeError, Exception) as exc:
        logger.error("消息反序列化失败: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Redis 聊天记忆实现
# ---------------------------------------------------------------------------

class RedisChatMemory(BaseChatMessageHistory):
    """
    基于 Redis List 的聊天消息历史。

    存储结构：
    - Redis Key: chat_memory:{session_id}
    - Redis Type: List
    - 每个元素: JSON 序列化的消息对象

    截断策略：
    - 消息数量上限（max_messages）：超过时删除最早的消息
    - Token 总量上限（max_tokens）：从后往前累加，超出部分截断
    - 双重保障，取更严格的限制
    """

    def __init__(
        self,
        redis_client: redis.Redis,
        session_id: str,
        max_messages: int = 50,
        max_tokens: int = 8000,
        ttl: int = 3600,
    ):
        """
        Args:
            redis_client: Redis 客户端实例
            session_id: 会话唯一标识
            max_messages: 最大消息数量
            max_tokens: 最大 Token 总量
            ttl: 会话过期时间（秒），默认 1 小时
        """
        self._redis = redis_client
        self._session_id = session_id
        self._max_messages = max_messages
        self._max_tokens = max_tokens
        self._ttl = ttl
        self._key = f"chat_memory:{session_id}"

    @property
    def messages(self) -> List[BaseMessage]:
        """
        从 Redis 加载历史消息列表。

        设计说明：
        - 每次读取都从 Redis 获取，保证多实例间数据一致
        - 反序列化失败的消息会被跳过，不影响整体可用性
        """
        try:
            raw_messages = self._redis.lrange(self._key, 0, -1)
            result = []
            for raw in raw_messages:
                msg = _deserialize_message(
                    raw.decode("utf-8") if isinstance(raw, bytes) else raw
                )
                if msg is not None:
                    result.append(msg)
            return result
        except redis.RedisError as exc:
            logger.error("从 Redis 加载消息失败: %s", exc)
            return []

    def add_message(self, message: BaseMessage) -> None:
        """
        添加一条消息到历史记录。

        处理流程：
        1. 序列化消息并 RPUSH 到 Redis List 尾部
        2. 执行消息数量截断
        3. 执行 Token 总量截断
        4. 刷新 TTL

        设计说明：
        - RPUSH 保证消息按时间顺序排列
        - 截断从头部（最早的消息）开始删除，保留最新上下文
        """
        try:
            serialized = _serialize_message(message)
            self._redis.rpush(self._key, serialized)

            # 执行截断策略
            self._truncate_by_message_count()
            self._truncate_by_token_limit()

            # 刷新过期时间
            self._redis.expire(self._key, self._ttl)

        except redis.RedisError as exc:
            logger.error("写入 Redis 消息失败: %s", exc)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """批量添加消息到历史记录"""
        for msg in messages:
            self.add_message(msg)

    def _truncate_by_message_count(self) -> None:
        """
        按消息数量截断：保留最新的 max_messages 条消息。

        实现方式：
        - 获取 List 长度，如果超出上限
        - 使用 LTRIM 保留尾部（最新的）消息
        """
        try:
            length = self._redis.llen(self._key)
            if length > self._max_messages:
                # 保留最新的 N 条消息（从尾部截取）
                start = length - self._max_messages
                self._redis.ltrim(self._key, start, -1)
                logger.debug(
                    "会话 %s 消息数截断: %d → %d",
                    self._session_id, length, self._max_messages,
                )
        except redis.RedisError as exc:
            logger.warning("消息数量截断失败: %s", exc)

    def _truncate_by_token_limit(self) -> None:
        """
        按 Token 总量截断：从最新消息往前累加 Token，超出部分删除。

        设计说明：
        - 这是 LLM 上下文窗口管理的关键策略
        - 从后往前遍历（保留最新的对话），累加 Token 直到达到上限
        - 超出部分的消息从头部删除
        """
        try:
            raw_messages = self._redis.lrange(self._key, 0, -1)
            if not raw_messages:
                return

            total_tokens = 0
            keep_from_index = 0

            # 从最新消息往前遍历，找到 Token 上限的边界
            for i in range(len(raw_messages) - 1, -1, -1):
                raw = raw_messages[i]
                text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                msg_tokens = estimate_tokens(text)

                if total_tokens + msg_tokens > self._max_tokens:
                    keep_from_index = i + 1
                    break
                total_tokens += msg_tokens
                keep_from_index = i

            # 如果需要截断
            if keep_from_index > 0:
                self._redis.ltrim(self._key, keep_from_index, -1)
                logger.debug(
                    "会话 %s Token 截断: 删除前 %d 条消息（Token 超限）",
                    self._session_id, keep_from_index,
                )
        except redis.RedisError as exc:
            logger.warning("Token 截断失败: %s", exc)

    def clear(self) -> None:
        """清空会话历史"""
        try:
            self._redis.delete(self._key)
            logger.info("会话 %s 历史已清空", self._session_id)
        except redis.RedisError as exc:
            logger.error("清空会话历史失败: %s", exc)

    @property
    def session_id(self) -> str:
        """获取会话 ID"""
        return self._session_id


# ---------------------------------------------------------------------------
# 会话记忆管理服务
# ---------------------------------------------------------------------------

class SessionMemoryService:
    """
    会话记忆管理服务：为每个用户维护独立的 RedisChatMemory 实例。

    设计说明：
    - 懒加载模式：首次请求时创建 RedisChatMemory 实例
    - 实例缓存：同一进程内复用实例，减少 Redis 连接开销
    - 从统一配置读取 Redis 连接参数和会话策略参数
    """

    def __init__(self):
        """初始化服务：建立 Redis 连接"""
        from app.config import settings

        self._redis_client = redis.Redis(
            host=settings.redis_stack_host,
            port=settings.redis_stack_port,
            decode_responses=False,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        self._max_messages = settings.session_max_messages
        self._max_tokens = settings.session_max_tokens
        self._ttl = settings.session_ttl

        # 实例缓存：user_id -> RedisChatMemory
        self._cache: dict[str, RedisChatMemory] = {}

        logger.info("SessionMemoryService 初始化完成")

    def get_memory(self, user_id: str) -> RedisChatMemory:
        """
        获取指定用户的会话记忆实例。

        Args:
            user_id: 用户唯一标识

        Returns:
            该用户对应的 RedisChatMemory 实例

        设计说明：
        - 缓存命中直接返回，避免重复创建
        - 缓存未命中时创建新实例并缓存
        - session_id 使用 user_id，实现用户级会话隔离
        """
        if user_id not in self._cache:
            self._cache[user_id] = RedisChatMemory(
                redis_client=self._redis_client,
                session_id=user_id,
                max_messages=self._max_messages,
                max_tokens=self._max_tokens,
                ttl=self._ttl,
            )
            logger.debug("为用户 %s 创建新的会话记忆实例", user_id)

        return self._cache[user_id]

    def clear_user_memory(self, user_id: str) -> None:
        """清空指定用户的会话记忆"""
        memory = self.get_memory(user_id)
        memory.clear()
        self._cache.pop(user_id, None)
