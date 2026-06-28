"""
异常分析编排服务模块

核心编排层，串联异常解析、RAG 检索、Agent 对话、Token 统计等全流程。

设计要点：
- 单一职责：仅负责流程编排，不包含具体业务逻辑
- 依赖注入：所有依赖通过构造函数注入，便于测试和替换
- 异步执行：全链路异步，适配 FastAPI 的高并发场景
- 可观测性：关键节点日志记录，便于问题排查
"""

import time
import logging
from typing import Optional

from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ExceptionInfo,
    RetrievalResult,
    TokenUsage,
)
from app.parser.exception_parser import ExceptionStackParser
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.result_reranker import ResultReranker
from app.agent.agent import TroubleshootingAgent
from app.services.session_memory import SessionMemoryService
from app.services.stats_service import TokenStatsService

logger = logging.getLogger(__name__)


class ExceptionAnalysisService:
    """
    异常分析编排服务

    处理流程：
    1. 结构化解析：将原始异常栈解析为结构化的 ExceptionInfo
    2. RAG 检索：从知识库中检索相关文档（可选）
    3. 结果重排：对检索结果进行相关性重排（可选）
    4. 消息构建：将异常信息 + RAG 文档 + 用户问题组装为富化消息
    5. Agent 对话：调用排障 Agent 生成分析报告
    6. Token 统计：估算本次请求的 Token 消耗并记录
    7. 响应组装：返回结构化的 AnalysisResponse
    """

    def __init__(
        self,
        parser: ExceptionStackParser,
        agent: TroubleshootingAgent,
        retriever: HybridRetriever,
        reranker: ResultReranker,
        session_memory: SessionMemoryService,
        stats_service: TokenStatsService,
    ):
        """
        通过依赖注入初始化所有协作组件。

        Args:
            parser: 异常栈解析器
            agent: 排障 Agent
            retriever: 混合检索器
            reranker: 结果重排器
            session_memory: 会话记忆服务
            stats_service: Token 统计服务
        """
        self._parser = parser
        self._agent = agent
        self._retriever = retriever
        self._reranker = reranker
        self._session_memory = session_memory
        self._stats_service = stats_service

        logger.info("ExceptionAnalysisService 初始化完成")

    async def analyze(self, request: AnalysisRequest) -> AnalysisResponse:
        """
        执行异常分析全流程。

        Args:
            request: 分析请求，包含异常栈、用户问题、配置参数等

        Returns:
            AnalysisResponse: 包含分析报告、检索文档、Token 用量等

        设计说明：
        - 全链路 try-except 保护，任何步骤失败不影响整体响应
        - 每个步骤的耗时都有独立计时，便于性能分析
        - RAG 检索和重排是可选步骤，由 request.enable_rag 控制
        """
        start_time = time.monotonic()
        user_id = request.user_id or "anonymous"

        # ---- 步骤 1：异常栈结构化解析 ----
        exception_info: Optional[ExceptionInfo] = None
        try:
            if request.stack_trace:
                parse_start = time.monotonic()
                exception_info = self._parser.parse(request.stack_trace)
                parse_elapsed = time.monotonic() - parse_start
                logger.info(
                    "异常解析完成 (耗时 %.2fs)，异常类型: %s",
                    parse_elapsed,
                    exception_info.exception_type if exception_info else "N/A",
                )
        except Exception as exc:
            logger.error("异常栈解析失败: %s", exc, exc_info=True)

        # ---- 步骤 2 & 3：RAG 检索 + 重排 ----
        retrieved_docs: list[RetrievalResult] = []
        if request.enable_rag:
            retrieved_docs = await self._retrieve_and_rerank(
                request, exception_info,
            )

        # ---- 步骤 4：构建富化消息 ----
        enriched_message = self._build_enriched_message(
            request=request,
            exception_info=exception_info,
            retrieved_docs=retrieved_docs,
        )

        # ---- 步骤 5：调用 Agent 生成分析报告 ----
        analysis_result = ""
        try:
            agent_start = time.monotonic()
            chat_memory = self._session_memory.get_memory(user_id)
            analysis_result = await self._agent.chat(
                user_id=user_id,
                message=enriched_message,
                chat_memory=chat_memory,
            )
            agent_elapsed = time.monotonic() - agent_start
            logger.info("Agent 对话完成 (耗时 %.2fs)", agent_elapsed)
        except Exception as exc:
            logger.error("Agent 对话失败: %s", exc, exc_info=True)
            analysis_result = (
                "分析过程遇到问题，请稍后重试。\n"
                f"技术细节：{str(exc)}"
            )

        # ---- 步骤 6：Token 用量估算与记录 ----
        token_usage = self._estimate_token_usage(
            enriched_message, analysis_result, retrieved_docs,
        )
        try:
            await self._stats_service.record_usage(user_id, token_usage)
        except Exception as exc:
            logger.warning("Token 统计记录失败: %s", exc)

        # ---- 步骤 7：组装响应 ----
        total_elapsed = time.monotonic() - start_time
        logger.info(
            "分析全流程完成 (总耗时 %.2fs)，用户: %s",
            total_elapsed, user_id,
        )

        return AnalysisResponse(
            diagnosis=analysis_result,
            exception_info=exception_info,
            relevant_docs=retrieved_docs,
            token_usage=token_usage,
            session_id=request.user_id,
            latency_ms=int(total_elapsed * 1000),
        )

    async def _retrieve_and_rerank(
        self,
        request: AnalysisRequest,
        exception_info: Optional[ExceptionInfo],
    ) -> list[RetrievalResult]:
        """
        执行 RAG 检索和可选的结果重排。

        设计说明：
        - 检索查询由异常信息和用户问题拼接而成
        - 优先使用根因异常构建查询，提升检索精度
        - 重排是可选步骤，由配置项 rag_enable_reranking 控制
        """
        # 构建检索查询：优先用根因异常 + 用户问题
        query_parts = []
        if exception_info:
            # 使用根因异常类型作为主要检索词
            root_cause = exception_info.get_root_cause()
            if hasattr(root_cause, 'exception_type') and root_cause.exception_type:
                query_parts.append(root_cause.exception_type)
            if hasattr(root_cause, 'message') and root_cause.message:
                query_parts.append(root_cause.message[:200])

        if request.question:
            query_parts.append(request.question)

        query = " ".join(query_parts) if query_parts else request.question or ""

        if not query.strip():
            logger.warning("RAG 检索查询为空，跳过检索")
            return []

        # 执行混合检索
        try:
            from app.config import settings
            top_k = 10  # 初次检索多取一些，留给重排筛选

            retrieved = self._retriever.retrieve(query, top_k=top_k)
            logger.info("RAG 检索返回 %d 条结果", len(retrieved))

            # 可选：结果重排
            if settings.rag_enable_reranking and retrieved:
                rerank_top_k = 5  # 重排后保留前 5 条
                retrieved = self._reranker.rerank(
                    query, retrieved, top_k=rerank_top_k,
                )
                logger.info("重排后保留 %d 条结果", len(retrieved))

            return retrieved

        except Exception as exc:
            logger.error("RAG 检索/重排失败: %s", exc, exc_info=True)
            return []

    def _build_enriched_message(
        self,
        request: AnalysisRequest,
        exception_info: Optional[ExceptionInfo],
        retrieved_docs: list[RetrievalResult],
    ) -> str:
        """
        构建发送给 Agent 的富化消息。

        消息结构：
        1. 结构化异常信息（如有）
        2. RAG 检索到的相关文档（如有）
        3. 用户的附加问题或描述

        设计说明：
        - 结构化异常比原始文本更利于 LLM 理解
        - RAG 文档作为参考上下文，帮助 Agent 给出更精准的建议
        - 明确分隔各部分，避免信息混淆
        """
        parts = []

        # 结构化异常信息
        if exception_info:
            parts.append("## 异常栈结构化分析\n")
            parts.append(f"**异常类型**: {exception_info.exception_type or '未知'}")
            parts.append(f"**异常消息**: {exception_info.message or '无'}")

            if exception_info.call_stack:
                parts.append(f"\n**调用栈** (共 {len(exception_info.call_stack)} 帧):")
                for i, frame in enumerate(exception_info.call_stack[:15]):  # 限制帧数
                    location = frame.to_readable_string()
                    parts.append(
                        f"  {i + 1}. `{location}`"
                    )

            if exception_info.caused_by_chain:
                parts.append("\n**异常链**:")
                for cause in exception_info.caused_by_chain:
                    cause_type = getattr(cause, 'exception_type', '') or ''
                    cause_msg = getattr(cause, 'message', '') or ''
                    parts.append(f"  - {cause_type}: {cause_msg}")

            parts.append("")

        # RAG 检索文档
        if retrieved_docs:
            parts.append("## 相关知识库文档\n")
            for i, doc in enumerate(retrieved_docs, 1):
                title = getattr(doc, 'title', '') or f'文档 {i}'
                content = getattr(doc, 'content', '') or ''
                score = doc.compute_fusion_score(0.3, 0.7)
                score_str = f" (相关度: {score:.2f})"

                # 截取文档内容，防止过长
                truncated = content[:1500]
                if len(content) > 1500:
                    truncated += "..."

                parts.append(f"### 文档 {i}: {title}{score_str}")
                parts.append(truncated)
                parts.append("")

        # 用户问题
        if request.question:
            parts.append("## 用户问题")
            parts.append(request.question)
            parts.append("")

        # 如果没有异常信息也没有问题，给出提示
        if not parts:
            parts.append("用户提交了一个空的异常分析请求，请提示用户提供异常栈信息。")

        # 原始异常栈（作为补充参考，放在最后）
        if request.stack_trace and exception_info:
            # 仅在结构化解析成功时附加原始栈（截断处理）
            raw_trace = request.stack_trace[:3000]
            if len(request.stack_trace) > 3000:
                raw_trace += "\n... (已截断)"
            parts.append("## 原始异常栈（参考）\n```")
            parts.append(raw_trace)
            parts.append("```")

        return "\n".join(parts)

    def _estimate_token_usage(
        self,
        input_message: str,
        output_message: str,
        retrieved_docs: list[RetrievalResult],
    ) -> TokenUsage:
        """
        估算本次请求的 Token 消耗。

        设计说明：
        - 使用与 session_memory 相同的 Token 估算逻辑
        - 分别统计 prompt_tokens（输入）和 completion_tokens（输出）
        - 总 Token = 输入 + 输出
        """
        from app.services.session_memory import estimate_tokens

        prompt_tokens = estimate_tokens(input_message)
        completion_tokens = estimate_tokens(output_message)

        # RAG 文档的 Token 也计入输入
        for doc in retrieved_docs:
            content = getattr(doc, 'content', '') or ''
            prompt_tokens += estimate_tokens(content)

        total_tokens = prompt_tokens + completion_tokens

        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
