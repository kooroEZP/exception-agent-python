"""
FastAPI 应用入口模块
==================
定义应用的生命周期管理、中间件注册、路由挂载和健康检查端点。

设计要点：
- 使用 asynccontextmanager 实现异步生命周期（启动/关闭），替代已废弃的 on_event 装饰器
- 启动时初始化 Redis 向量索引，确保服务就绪后即可接受检索请求
- 中间件按职责分层：限流 -> 错误处理 -> 路由
- 健康检查端点供 Docker HEALTHCHECK 和负载均衡器探活使用
"""

from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging

# ===== 日志配置 =====
# 统一日志格式：时间戳 [级别] 模块名 - 消息内容
# 生产环境可通过 structlog 替换为结构化 JSON 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器
    -----------------
    startup 阶段：
      1. 连接 Redis Stack
      2. 创建/验证向量索引（FT.CREATE），若已存在则跳过
    shutdown 阶段：
      1. 释放资源，记录关闭日志
    """
    # ---------- 启动阶段 ----------
    logging.info("启动异常排障Agent服务...")

    # 初始化向量索引：确保 RediSearch 索引结构存在
    from app.rag.vector_store import VectorStore

    vs = VectorStore()
    vs.ensure_index()
    logging.info("向量索引初始化完成")

    yield  # 应用运行中...

    # ---------- 关闭阶段 ----------
    logging.info("服务关闭")


# ===== 创建 FastAPI 应用实例 =====
app = FastAPI(
    title="Java异常智能排障Agent",
    description="基于FastAPI + LangChain的AI异常排障系统",
    version="1.0.0",
    lifespan=lifespan,
)

# ===== 注册中间件 =====
# 限流中间件：基于 IP 的滑动窗口限流，防止 API 滥用
from app.middleware.rate_limiter import RateLimitMiddleware
# 错误处理：统一捕获异常并返回结构化 JSON 错误响应
from app.middleware.error_handler import register_handlers

app.add_middleware(RateLimitMiddleware)
register_handlers(app)

# ===== 挂载路由 =====
from app.api.routes import router
app.include_router(router)


# ===== 健康检查端点 =====
@app.get("/health")
async def health_check():
    """
    健康检查探针
    -----------
    供 Docker HEALTHCHECK、Kubernetes liveness/readiness probe
    以及负载均衡器探活使用。返回 200 即表示服务可用。
    """
    return {"status": "ok"}
