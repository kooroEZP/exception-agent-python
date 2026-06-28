"""
API 路由模块

定义所有 HTTP 接口端点，采用 FastAPI 依赖注入模式。

设计要点：
- RESTful 风格路由设计，版本号前缀 /api/v1
- 依赖注入：所有服务通过 Depends() 注入，解耦组件生命周期
- 统一响应格式：所有端点返回 ApiResponse 包装
- 请求校验：利用 Pydantic v2 自动完成请求体校验
- 异常处理：委托给全局错误处理中间件
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Header

from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    KnowledgeDocRequest,
    ApiResponse,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 路由定义
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/v1", tags=["异常排障 Agent"])


# ---------------------------------------------------------------------------
# 依赖注入工厂函数
# ---------------------------------------------------------------------------

def _get_analysis_service():
    """
    获取异常分析服务实例（依赖注入）。

    设计说明：
    - 采用模块级单例模式，避免每次请求重复创建服务
    - 服务内部组件在首次调用时完成初始化
    """
    from app.services.analysis_service import ExceptionAnalysisService
    from app.parser.exception_parser import ExceptionStackParser
    from app.agent.agent import TroubleshootingAgent
    from app.rag.hybrid_retriever import HybridRetriever
    from app.rag.result_reranker import ResultReranker
    from app.services.session_memory import SessionMemoryService
    from app.services.stats_service import TokenStatsService

    # 模块级缓存
    if not hasattr(_get_analysis_service, "_instance"):
        _get_analysis_service._instance = ExceptionAnalysisService(
            parser=ExceptionStackParser(),
            agent=TroubleshootingAgent(),
            retriever=HybridRetriever(),
            reranker=ResultReranker(),
            session_memory=SessionMemoryService(),
            stats_service=TokenStatsService(),
        )
    return _get_analysis_service._instance


def _get_knowledge_service():
    """获取知识库管理服务实例（依赖注入）"""
    from app.services.knowledge_service import KnowledgeBaseService
    from app.rag.document_chunker import DocumentChunker
    from app.rag.vector_store import VectorStore
    from app.rag.bm25_scorer import BM25Scorer

    if not hasattr(_get_knowledge_service, "_instance"):
        _get_knowledge_service._instance = KnowledgeBaseService(
            chunker=DocumentChunker(),
            vector_store=VectorStore(),
            bm25_scorer=BM25Scorer(),
        )
    return _get_knowledge_service._instance


def _get_stats_service():
    """获取 Token 统计服务实例（依赖注入）"""
    from app.services.stats_service import TokenStatsService

    if not hasattr(_get_stats_service, "_instance"):
        _get_stats_service._instance = TokenStatsService()
    return _get_stats_service._instance


# ---------------------------------------------------------------------------
# 异常分析端点
# ---------------------------------------------------------------------------

@router.post(
    "/analysis/analyze",
    response_model=ApiResponse,
    summary="分析 Java 异常",
    description="提交异常栈信息，获取 AI 驱动的结构化分析报告",
)
async def analyze_exception(
    request: AnalysisRequest,
    x_user_id: Optional[str] = Header(None, alias="X-User-Id"),
    analysis_service=Depends(_get_analysis_service),
) -> ApiResponse:
    """
    异常分析主接口。

    接收异常栈文本和用户描述，经过解析、检索、Agent 对话后
    返回结构化的分析报告。

    请求流程：
    1. 请求体校验（Pydantic 自动完成）
    2. 速率限制检查（由中间件处理）
    3. 调用分析服务执行全流程
    4. 包装为统一响应格式返回
    """
    # 如果请求体中未指定 user_id，使用 Header 中的值
    if not request.user_id and x_user_id:
        request.user_id = x_user_id

    try:
        result: AnalysisResponse = await analysis_service.analyze(request)
        return ApiResponse.success(
            data=result.model_dump(),
        )
    except Exception as exc:
        logger.error("异常分析失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"分析失败: {str(exc)}",
        )


# ---------------------------------------------------------------------------
# 知识库管理端点
# ---------------------------------------------------------------------------

@router.post(
    "/knowledge/upload",
    response_model=ApiResponse,
    summary="上传知识文档",
    description="上传文档到 RAG 知识库，支持 Markdown、HTML、纯文本格式",
)
async def upload_document(
    request: KnowledgeDocRequest,
    knowledge_service=Depends(_get_knowledge_service),
) -> ApiResponse:
    """
    知识文档上传接口。

    接收文档内容，经过分块、向量化后存入双通道知识库。
    返回文档 ID 供后续管理使用。
    """
    try:
        doc_id = await knowledge_service.upload_document(request)
        return ApiResponse.success(
            data={"doc_id": doc_id},
        )
    except ValueError as exc:
        return ApiResponse.error(
            code=400,
            message=f"参数错误: {str(exc)}",
        )
    except Exception as exc:
        logger.error("文档上传失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"文档上传失败: {str(exc)}",
        )


@router.delete(
    "/knowledge/{doc_id}",
    response_model=ApiResponse,
    summary="删除知识文档",
    description="从知识库中删除指定文档及其所有分块",
)
async def delete_document(
    doc_id: str,
    knowledge_service=Depends(_get_knowledge_service),
) -> ApiResponse:
    """知识文档删除接口"""
    try:
        await knowledge_service.delete_document(doc_id)
        return ApiResponse.success(
            data=None,
        )
    except Exception as exc:
        logger.error("文档删除失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"文档删除失败: {str(exc)}",
        )


@router.get(
    "/knowledge/list",
    response_model=ApiResponse,
    summary="列出知识文档",
    description="获取知识库中所有已上传的文档 ID 列表",
)
async def list_documents(
    knowledge_service=Depends(_get_knowledge_service),
) -> ApiResponse:
    """知识文档列表接口"""
    try:
        doc_ids = await knowledge_service.list_documents()
        return ApiResponse.success(
            data={"documents": doc_ids, "total": len(doc_ids)},
        )
    except Exception as exc:
        logger.error("文档列表查询失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"查询失败: {str(exc)}",
        )


# ---------------------------------------------------------------------------
# 统计端点
# ---------------------------------------------------------------------------

@router.get(
    "/stats/user/{user_id}",
    response_model=ApiResponse,
    summary="获取用户 Token 统计",
    description="查询指定用户的累计 Token 消耗和请求次数",
)
async def get_user_stats(
    user_id: str,
    stats_service=Depends(_get_stats_service),
) -> ApiResponse:
    """用户级 Token 统计查询接口"""
    try:
        stats = await stats_service.get_user_stats(user_id)
        return ApiResponse.success(
            data=stats,
        )
    except Exception as exc:
        logger.error("用户统计查询失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"查询失败: {str(exc)}",
        )


@router.get(
    "/stats/global",
    response_model=ApiResponse,
    summary="获取全局 Token 统计",
    description="查询系统全局的累计 Token 消耗和请求次数",
)
async def get_global_stats(
    stats_service=Depends(_get_stats_service),
) -> ApiResponse:
    """全局 Token 统计查询接口"""
    try:
        stats = await stats_service.get_global_stats()
        return ApiResponse.success(
            data=stats,
        )
    except Exception as exc:
        logger.error("全局统计查询失败: %s", exc, exc_info=True)
        return ApiResponse.error(
            code=500,
            message=f"查询失败: {str(exc)}",
        )
