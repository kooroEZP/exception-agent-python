"""
数据模型定义层

设计决策：
- 使用 Pydantic v2 BaseModel，获得运行时类型校验与序列化能力
- 所有模型均提供 to_xxx 辅助方法，方便上层业务直接消费
- 枚举使用 str + Enum 混合，JSON 序列化时直接输出字符串
- raw_text 保留原文，便于调试与审计
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Optional, List

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────
# 堆栈帧 & 异常链
# ──────────────────────────────────────────────────────────────


class StackFrame(BaseModel):
    """
    Java 堆栈中的单帧信息。

    - application_frame: 标记是否为用户代码帧（非框架/SDK），
      用于在 RAG 检索时聚焦业务代码位置。
    """

    class_name: str
    method_name: str
    file_name: Optional[str] = None
    line_number: int = -1
    application_frame: bool = False

    def to_readable_string(self) -> str:
        """生成与 Java 堆栈格式一致的可读字符串"""
        if self.line_number > 0:
            location = f"{self.file_name}:{self.line_number}"
        else:
            location = self.file_name or "Unknown Source"
        return f"{self.class_name}.{self.method_name}({location})"


class CausedByInfo(BaseModel):
    """
    异常链中的一环（Caused by 段）。

    保留 first_frame 用于快速定位根因发生位置，
    无需遍历完整调用栈。
    """

    exception_type: str
    message: Optional[str] = None
    first_frame: Optional[StackFrame] = None

    def to_readable_string(self) -> str:
        s = f"Caused by: {self.exception_type}"
        if self.message:
            s += f": {self.message}"
        if self.first_frame:
            s += f"\n    at {self.first_frame.to_readable_string()}"
        return s


class ExceptionInfo(BaseModel):
    """
    完整异常解析结果。

    - call_stack: 顶层异常的完整调用栈
    - caused_by_chain: 按出现顺序排列的异常链，最后一项即根因
    - raw_text: 保留原始堆栈文本，便于回溯
    """

    exception_type: str
    message: Optional[str] = None
    top_frame: Optional[StackFrame] = None
    call_stack: List[StackFrame] = Field(default_factory=list)
    caused_by_chain: List[CausedByInfo] = Field(default_factory=list)
    raw_text: Optional[str] = None

    def get_root_cause(self) -> CausedByInfo:
        """
        获取根因异常。

        策略：取 caused_by_chain 最后一项；若链为空则自身即根因。
        """
        if self.caused_by_chain:
            return self.caused_by_chain[-1]
        return CausedByInfo(
            exception_type=self.exception_type,
            message=self.message,
            first_frame=self.top_frame,
        )

    def get_application_frames(self) -> List[StackFrame]:
        """过滤出用户代码帧，排除框架/SDK 噪声"""
        return [f for f in self.call_stack if f.application_frame]

    def to_searchable_summary(self) -> str:
        """
        构建结构化摘要，用于 RAG 检索 query。

        包含：异常类型、错误消息、报错位置、应用调用链、根因。
        中文标签便于中文知识库匹配。
        """
        lines = [
            f"异常类型: {self.exception_type}",
            f"错误消息: {self.message}",
        ]
        if self.top_frame:
            lines.append(f"报错位置: {self.top_frame.to_readable_string()}")
        app_frames = self.get_application_frames()
        if app_frames:
            lines.append("应用调用链:")
            for f in app_frames:
                lines.append(f"  -> {f.to_readable_string()}")
        root = self.get_root_cause()
        if root.exception_type != self.exception_type:
            lines.append(f"根因: {root.to_readable_string()}")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────
# 内容 & 检索
# ──────────────────────────────────────────────────────────────


class ContentType(str, Enum):
    """知识文档内容类型，影响分块策略选择"""

    CODE_SNIPPET = "CODE_SNIPPET"
    STACK_TRACE = "STACK_TRACE"
    NORMAL_TEXT = "NORMAL_TEXT"


class RetrievalResult(BaseModel):
    """
    单条检索结果。

    - keyword_score / vector_score: 两路检索的原始得分，
      融合前需做 Min-Max 归一化。
    """

    doc_id: str
    title: str = ""
    content: str = ""
    keyword_score: float = 0.0
    vector_score: float = 0.0

    def compute_fusion_score(self, kw_weight: float, vec_weight: float) -> float:
        """加权融合得分，用于最终排序"""
        return kw_weight * self.keyword_score + vec_weight * self.vector_score


# ──────────────────────────────────────────────────────────────
# Token 用量
# ──────────────────────────────────────────────────────────────


class TokenUsage(BaseModel):
    """LLM 调用 Token 消耗统计"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_name: str = "estimated"
    latency_ms: int = 0


# ──────────────────────────────────────────────────────────────
# API 请求 / 响应
# ──────────────────────────────────────────────────────────────


class AnalysisRequest(BaseModel):
    """异常分析请求体"""

    user_id: str = Field(..., description="用户ID")
    stack_trace: str = Field(..., description="Java异常堆栈原文")
    question: Optional[str] = Field(None, description="补充问题描述")
    enable_rag: bool = Field(True, description="是否启用RAG检索")
    top_k: int = Field(5, ge=1, le=20, description="RAG返回数量")


class AnalysisResponse(BaseModel):
    """异常分析响应体"""

    diagnosis: str
    exception_info: Optional[ExceptionInfo] = None
    relevant_docs: List[RetrievalResult] = Field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    session_id: str = ""
    latency_ms: int = 0


class KnowledgeDocRequest(BaseModel):
    """知识文档入库请求"""

    title: str
    content: str
    content_type: ContentType = ContentType.NORMAL_TEXT
    tags: List[str] = Field(default_factory=list)


class ApiResponse(BaseModel):
    """
    统一 API 响应包装。

    提供 success / error 工厂方法，保持接口风格一致。
    timestamp 使用毫秒级时间戳，便于前端排序与日志关联。
    """

    code: int = 200
    message: str = "success"
    data: Optional[dict] = None
    timestamp: int = Field(default_factory=lambda: int(time.time() * 1000))

    @classmethod
    def success(cls, data: dict | None = None) -> "ApiResponse":
        return cls(code=200, message="success", data=data)

    @classmethod
    def error(cls, code: int, message: str, data: dict | None = None) -> "ApiResponse":
        return cls(code=code, message=message, data=data)
