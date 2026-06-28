"""
Token 用量统计服务模块

基于 Redis HASH 实现的 Token 消耗追踪与统计。

设计要点：
- 使用 Redis HASH 存储多维度统计数据（请求次数、各类型 Token 数）
- 支持用户级和全局两个维度的统计
- 原子递增操作，保证并发安全
- 统计数据持久化（无 TTL），支持历史分析
"""

import logging
import time
from typing import Optional

import redis

from app.models.schemas import TokenUsage

logger = logging.getLogger(__name__)

# Redis Key 前缀
_USER_STATS_PREFIX = "token_stats:user:"
_GLOBAL_STATS_KEY = "token_stats:global"


class TokenStatsService:
    """
    Token 用量统计服务

    存储结构（Redis HASH）：
    - Key: token_stats:user:{user_id}
      Fields:
        - total_requests: 总请求次数
        - total_prompt_tokens: 累计输入 Token
        - total_completion_tokens: 累计输出 Token
        - total_tokens: 累计总 Token
        - last_request_time: 最近请求时间戳

    - Key: token_stats:global
      Fields: 同上，汇总所有用户的数据
    """

    def __init__(self, redis_client: Optional[redis.Redis] = None):
        """
        初始化统计服务。

        Args:
            redis_client: Redis 客户端实例，为 None 时从配置创建
        """
        if redis_client is not None:
            self._redis = redis_client
        else:
            from app.config import settings
            self._redis = redis.Redis(
                host=settings.redis_stack_host,
                port=settings.redis_stack_port,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )

        logger.info("TokenStatsService 初始化完成")

    async def record_usage(
        self,
        user_id: str,
        token_usage: TokenUsage,
    ) -> None:
        """
        记录一次请求的 Token 用量。

        同时更新用户级和全局两个维度的统计数据。

        Args:
            user_id: 用户标识
            token_usage: 本次请求的 Token 用量

        设计说明：
        - 使用 HINCRBY 原子递增，保证并发安全
        - Pipeline 批量提交，减少 Redis 往返次数
        - 记录最后请求时间，便于分析用户活跃度
        """
        user_key = f"{_USER_STATS_PREFIX}{user_id}"
        current_time = str(int(time.time()))

        try:
            # 使用 Pipeline 批量执行，减少网络往返
            pipe = self._redis.pipeline()

            # 更新用户级统计
            pipe.hincrby(user_key, "total_requests", 1)
            pipe.hincrby(user_key, "total_prompt_tokens", token_usage.prompt_tokens)
            pipe.hincrby(user_key, "total_completion_tokens", token_usage.completion_tokens)
            pipe.hincrby(user_key, "total_tokens", token_usage.total_tokens)
            pipe.hset(user_key, "last_request_time", current_time)

            # 更新全局统计
            pipe.hincrby(_GLOBAL_STATS_KEY, "total_requests", 1)
            pipe.hincrby(_GLOBAL_STATS_KEY, "total_prompt_tokens", token_usage.prompt_tokens)
            pipe.hincrby(_GLOBAL_STATS_KEY, "total_completion_tokens", token_usage.completion_tokens)
            pipe.hincrby(_GLOBAL_STATS_KEY, "total_tokens", token_usage.total_tokens)
            pipe.hset(_GLOBAL_STATS_KEY, "last_request_time", current_time)

            pipe.execute()

            logger.debug(
                "Token 用量已记录 - 用户: %s, prompt: %d, completion: %d, total: %d",
                user_id,
                token_usage.prompt_tokens,
                token_usage.completion_tokens,
                token_usage.total_tokens,
            )

        except redis.RedisError as exc:
            logger.error("Token 用量记录失败: %s", exc)
            raise

    async def get_user_stats(self, user_id: str) -> dict:
        """
        获取指定用户的 Token 统计信息。

        Args:
            user_id: 用户标识

        Returns:
            包含统计字段的字典：
            {
                "user_id": str,
                "total_requests": int,
                "total_prompt_tokens": int,
                "total_completion_tokens": int,
                "total_tokens": int,
                "last_request_time": int | None,
            }
        """
        user_key = f"{_USER_STATS_PREFIX}{user_id}"

        try:
            stats = self._redis.hgetall(user_key)

            return {
                "user_id": user_id,
                "total_requests": int(stats.get("total_requests", 0)),
                "total_prompt_tokens": int(stats.get("total_prompt_tokens", 0)),
                "total_completion_tokens": int(stats.get("total_completion_tokens", 0)),
                "total_tokens": int(stats.get("total_tokens", 0)),
                "last_request_time": (
                    int(stats["last_request_time"])
                    if "last_request_time" in stats
                    else None
                ),
            }

        except redis.RedisError as exc:
            logger.error("获取用户统计失败 (user_id=%s): %s", user_id, exc)
            return {
                "user_id": user_id,
                "total_requests": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "last_request_time": None,
            }

    async def get_global_stats(self) -> dict:
        """
        获取全局 Token 统计信息。

        Returns:
            包含全局统计字段的字典：
            {
                "total_requests": int,
                "total_prompt_tokens": int,
                "total_completion_tokens": int,
                "total_tokens": int,
                "last_request_time": int | None,
            }
        """
        try:
            stats = self._redis.hgetall(_GLOBAL_STATS_KEY)

            return {
                "total_requests": int(stats.get("total_requests", 0)),
                "total_prompt_tokens": int(stats.get("total_prompt_tokens", 0)),
                "total_completion_tokens": int(stats.get("total_completion_tokens", 0)),
                "total_tokens": int(stats.get("total_tokens", 0)),
                "last_request_time": (
                    int(stats["last_request_time"])
                    if "last_request_time" in stats
                    else None
                ),
            }

        except redis.RedisError as exc:
            logger.error("获取全局统计失败: %s", exc)
            return {
                "total_requests": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "last_request_time": None,
            }
