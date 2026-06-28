"""
速率限制中间件模块

基于 Redis 滑动窗口算法实现的请求速率控制。

设计要点：
- 滑动窗口算法：比固定窗口更精确地控制请求速率
- Lua 脚本原子操作：避免并发场景下的竞态条件
- 多维度限流：支持用户级和全局级限流
- 灵活的用户识别：优先请求体 → 请求头 → IP 地址
- 友好的限流响应：429 状态码 + Retry-After 头
"""

import json
import time
import logging
from typing import Optional

import redis
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

from app.middleware.error_handler import RateLimitError  # noqa: F401


# ---------------------------------------------------------------------------
# Lua 脚本：原子化的滑动窗口限流
# ---------------------------------------------------------------------------

# 滑动窗口限流 Lua 脚本
# 参数: KEYS[1]=限流key, ARGV[1]=窗口大小(秒), ARGV[2]=最大请求数, ARGV[3]=当前时间戳
# 返回: 1=允许, 0=拒绝
_RATE_LIMIT_LUA_SCRIPT = """
local key = KEYS[1]
local window = tonumber(ARGV[1])
local max_requests = tonumber(ARGV[2])
local now = tonumber(ARGV[3])

-- 移除窗口外的记录
local window_start = now - window
redis.call('ZREMRANGEBYSCORE', key, '-inf', window_start)

-- 统计窗口内的请求数
local current_count = redis.call('ZCARD', key)

if current_count < max_requests then
    -- 未超限：添加当前请求并设置过期
    redis.call('ZADD', key, now, now .. '-' .. math.random(1000000))
    redis.call('EXPIRE', key, window)
    return 1
else
    -- 已超限：返回拒绝
    redis.call('EXPIRE', key, window)
    return 0
end
"""


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    基于 Redis 滑动窗口的速率限制中间件。

    工作原理：
    1. 从请求中识别用户身份（请求体 user_id / X-User-Id Header / IP）
    2. 使用 Redis Sorted Set 记录请求时间戳
    3. Lua 脚本原子化地执行窗口清理 + 计数 + 限流判断
    4. 超限时返回 429 Too Many Requests

    配置参数：
    - rate_limit_rpm: 每分钟允许的最大请求数
    - 窗口大小: 60 秒（1 分钟）

    设计考量：
    - 使用 Sorted Set 而非简单计数器，支持精确的滑动窗口
    - Lua 脚本保证原子性，避免 Redis 的竞态条件
    - 健康检查等系统接口不受限流影响
    """

    # 不受限流影响的路径前缀
    _EXEMPT_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    def __init__(
        self,
        app,
        redis_client: Optional[redis.Redis] = None,
        rate_limit_rpm: int = 60,
    ):
        """
        Args:
            app: FastAPI 应用实例
            redis_client: Redis 客户端，为 None 时从配置创建
            rate_limit_rpm: 每分钟最大请求数
        """
        super().__init__(app)

        if redis_client is not None:
            self._redis = redis_client
        else:
            from app.config import settings
            self._redis = redis.Redis(
                host=settings.redis_stack_host,
                port=settings.redis_stack_port,
                decode_responses=True,
                socket_timeout=3,
                socket_connect_timeout=3,
            )
            rate_limit_rpm = settings.rate_limit_rpm

        self._rate_limit_rpm = rate_limit_rpm
        self._window_seconds = 60  # 滑动窗口大小：1 分钟

        # 注册 Lua 脚本
        self._lua_sha = self._redis.script_load(_RATE_LIMIT_LUA_SCRIPT)

        logger.info(
            "RateLimitMiddleware 初始化完成: %d RPM, 窗口 %ds",
            self._rate_limit_rpm, self._window_seconds,
        )

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """
        中间件核心逻辑：对每个请求执行速率检查。

        处理流程：
        1. 判断请求路径是否在豁免列表中
        2. 提取用户身份标识
        3. 执行滑动窗口限流检查
        4. 通过则放行，超限则返回 429
        """
        # 豁免路径检查
        path = request.url.path
        if any(path.startswith(exempt) for exempt in self._EXEMPT_PATHS):
            return await call_next(request)

        # 提取用户标识
        user_id = await self._extract_user_id(request)

        # 执行限流检查
        try:
            allowed = self._check_rate_limit(user_id)

            if not allowed:
                logger.warning(
                    "速率限制触发: user=%s, path=%s, limit=%d RPM",
                    user_id, path, self._rate_limit_rpm,
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "success": False,
                        "data": None,
                        "message": "请求过于频繁，请稍后重试",
                    },
                    headers={
                        "Retry-After": str(self._window_seconds),
                        "X-RateLimit-Limit": str(self._rate_limit_rpm),
                        "X-RateLimit-Window": f"{self._window_seconds}s",
                    },
                )

        except redis.RedisError as exc:
            # Redis 不可用时放行请求（降级策略：宁可多请求也不拒绝服务）
            logger.warning("限流 Redis 检查失败，放行请求: %s", exc)

        # 正常放行
        response = await call_next(request)

        # 在响应头中附加限流信息
        response.headers["X-RateLimit-Limit"] = str(self._rate_limit_rpm)
        return response

    async def _extract_user_id(self, request: Request) -> str:
        """
        从请求中提取用户身份标识。

        优先级策略：
        1. POST 请求体中的 user_id 字段
        2. 请求头 X-User-Id
        3. 客户端 IP 地址（最终兜底）

        设计说明：
        - 多策略兜底保证总能识别用户
        - IP 兜底确保未登录用户也受限流保护
        """
        # 策略 1：尝试从请求体提取（仅 POST/PUT/PATCH）
        if request.method in ("POST", "PUT", "PATCH"):
            try:
                body = await request.body()
                if body:
                    data = json.loads(body)
                    user_id = data.get("user_id")
                    if user_id:
                        return str(user_id)
            except (json.JSONDecodeError, Exception):
                pass

        # 策略 2：请求头
        header_user_id = request.headers.get("X-User-Id")
        if header_user_id:
            return header_user_id

        # 策略 3：IP 地址兜底
        client = request.client
        if client:
            return f"ip:{client.host}"

        return "anonymous"

    def _check_rate_limit(self, user_id: str) -> bool:
        """
        执行滑动窗口限流检查。

        Args:
            user_id: 用户标识

        Returns:
            True=允许请求, False=拒绝请求

        设计说明：
        - 使用 EVALSHA 调用预加载的 Lua 脚本
        - Sorted Set 的 score 存储时间戳，支持精确的窗口计算
        - 限流 Key 格式: rate_limit:{user_id}:{window_label}
        """
        key = f"rate_limit:{user_id}"
        now = time.time()

        try:
            result = self._redis.evalsha(
                self._lua_sha,
                1,              # numkeys
                key,            # KEYS[1]
                self._window_seconds,  # ARGV[1]: 窗口大小
                self._rate_limit_rpm,  # ARGV[2]: 最大请求数
                now,                   # ARGV[3]: 当前时间戳
            )
            return result == 1
        except redis.exceptions.NoScriptError:
            # Lua 脚本丢失（Redis 重启后），重新加载
            logger.warning("Lua 脚本丢失，重新加载")
            self._lua_sha = self._redis.script_load(_RATE_LIMIT_LUA_SCRIPT)
            return self._check_rate_limit(user_id)
