"""
全局错误处理中间件模块

为 FastAPI 应用提供统一的异常捕获与响应格式化。

设计要点：
- 分层异常处理：每种异常类型对应独立的处理器
- 统一响应格式：所有错误都包装为 ApiResponse 格式返回
- 安全考虑：生产环境隐藏内部异常堆栈，仅返回错误摘要
- 可扩展：通过 register_handlers() 统一注册，便于添加新异常类型
"""

import logging
from typing import Optional

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 自定义业务异常
# ---------------------------------------------------------------------------

class BusinessException(Exception):
    """
    业务逻辑异常基类。

    用于表示可预期的业务错误，区别于系统级异常。
    例如：文档不存在、参数不合法等。
    """

    def __init__(
        self,
        message: str = "业务处理异常",
        code: int = 400,
        detail: Optional[str] = None,
    ):
        self.message = message
        self.code = code
        self.detail = detail
        super().__init__(self.message)


class RateLimitError(Exception):
    """
    速率限制异常。

    当用户请求频率超过阈值时抛出，对应 HTTP 429 状态码。
    注意：此异常也可由 rate_limiter.py 中的同名类抛出，
    此处提供统一的处理入口。
    """

    def __init__(
        self,
        message: str = "请求过于频繁，请稍后重试",
        retry_after: int = 60,
    ):
        self.message = message
        self.retry_after = retry_after
        super().__init__(self.message)


# ---------------------------------------------------------------------------
# 统一错误响应构建器
# ---------------------------------------------------------------------------

def _build_error_response(
    status_code: int,
    message: str,
    detail: Optional[str] = None,
    headers: Optional[dict] = None,
) -> JSONResponse:
    """
    构建统一的错误响应。

    响应格式与 ApiResponse 保持一致：
    {
        "success": false,
        "data": null,
        "message": "错误描述"
    }

    Args:
        status_code: HTTP 状态码
        message: 用户可读的错误描述
        detail: 可选的详细错误信息（开发环境可见）
        headers: 可选的额外响应头
    """
    content = {
        "success": False,
        "data": None,
        "message": message,
    }

    # 开发环境下附加详细信息
    if detail:
        content["detail"] = detail

    return JSONResponse(
        status_code=status_code,
        content=content,
        headers=headers,
    )


# ---------------------------------------------------------------------------
# 异常处理器注册
# ---------------------------------------------------------------------------

def register_handlers(app: FastAPI) -> None:
    """
    向 FastAPI 应用注册所有全局异常处理器。

    在应用启动时调用一次，将所有自定义和框架异常
    映射到统一的处理逻辑。

    Args:
        app: FastAPI 应用实例

    使用示例：
        from app.middleware.error_handler import register_handlers
        app = FastAPI()
        register_handlers(app)
    """

    # ---- 处理器 1: Pydantic 请求校验错误 (400) ----
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """
        处理请求体校验失败（Pydantic ValidationError）。

        常见场景：
        - 必填字段缺失
        - 字段类型不匹配
        - 字段值超出范围

        返回 400 Bad Request，包含具体的校验错误信息。
        """
        # 提取校验错误的可读描述
        errors = []
        for error in exc.errors():
            field = ".".join(str(loc) for loc in error.get("loc", []))
            msg = error.get("msg", "")
            errors.append(f"  - {field}: {msg}")

        detail = "\n".join(errors) if errors else "请检查请求参数"

        logger.warning(
            "请求校验失败: %s %s\n%s",
            request.method, request.url.path, detail,
        )

        return _build_error_response(
            status_code=400,
            message="请求参数校验失败",
            detail=detail,
        )

    # ---- 处理器 2: Pydantic 模型校验错误 (400) ----
    @app.exception_handler(ValidationError)
    async def pydantic_validation_handler(
        request: Request,
        exc: ValidationError,
    ) -> JSONResponse:
        """
        处理 Pydantic 模型校验异常（非请求体场景）。

        例如：服务层构造模型时字段校验失败。
        """
        logger.warning("模型校验失败: %s", exc)

        return _build_error_response(
            status_code=400,
            message="数据校验失败",
            detail=str(exc),
        )

    # ---- 处理器 3: 速率限制异常 (429) ----
    @app.exception_handler(RateLimitError)
    async def rate_limit_handler(
        request: Request,
        exc: RateLimitError,
    ) -> JSONResponse:
        """
        处理速率限制异常。

        返回 429 Too Many Requests，附带 Retry-After 头
        告知客户端何时可以重试。
        """
        logger.warning(
            "速率限制: %s %s - %s",
            request.method, request.url.path, exc.message,
        )

        return _build_error_response(
            status_code=429,
            message=exc.message,
            headers={
                "Retry-After": str(exc.retry_after),
            },
        )

    # ---- 处理器 4: 业务逻辑异常 (自定义状态码) ----
    @app.exception_handler(BusinessException)
    async def business_exception_handler(
        request: Request,
        exc: BusinessException,
    ) -> JSONResponse:
        """
        处理业务逻辑异常。

        业务异常是可预期的错误，日志级别为 WARNING 而非 ERROR。
        返回的状态码由异常实例指定（默认 400）。
        """
        logger.warning(
            "业务异常: %s %s - [%d] %s",
            request.method, request.url.path, exc.code, exc.message,
        )

        return _build_error_response(
            status_code=exc.code,
            message=exc.message,
            detail=exc.detail,
        )

    # ---- 处理器 5: 未捕获异常兜底 (500) ----
    @app.exception_handler(Exception)
    async def generic_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        """
        兜底处理所有未捕获的异常。

        设计要点：
        - 日志级别 ERROR，包含完整堆栈信息
        - 响应中隐藏内部细节，避免信息泄露
        - 返回通用的 500 错误提示
        """
        logger.error(
            "未捕获异常: %s %s\n%s",
            request.method,
            request.url.path,
            exc,
            exc_info=True,
        )

        return _build_error_response(
            status_code=500,
            message="服务内部错误，请稍后重试或联系管理员",
            # 生产环境不暴露详细错误
            detail=None,
        )

    logger.info("全局异常处理器注册完成")
