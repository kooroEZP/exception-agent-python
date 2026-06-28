"""
文档分块器

设计决策：
- 不同类型的内容采用不同分块策略，避免一刀切导致语义被截断
- NORMAL_TEXT: 按段落分割 + 滑动窗口重叠，保证上下文连贯
- CODE_SNIPPET: 按方法边界分割，保持代码完整性
- STACK_TRACE: 按 Caused by 边界分割，每个异常链独立成块
- 所有配置参数从 app.config.settings 读取，便于运维调整
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List

from app.config import settings
from app.models.schemas import ContentType

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """
    分块后的文档片段。

    - chunk_index / total_chunks: 用于展示和排序，同一文档的块按 index 排序
    - content_type: 保留原始类型，下游可据此做差异化处理
    """

    title: str
    content: str
    chunk_index: int = 0
    total_chunks: int = 1
    content_type: str = ContentType.NORMAL_TEXT.value


class DocumentChunker:
    """
    文档分块器，根据内容类型选择最优分块策略。

    使用方式：
        chunker = DocumentChunker()
        chunks = chunker.chunk("标题", "内容...", ContentType.CODE_SNIPPET)
    """

    def __init__(self) -> None:
        # 从全局配置读取分块参数
        self._normal_max_size = settings.rag_normal_chunk_size
        self._normal_overlap = settings.rag_normal_overlap
        self._code_max_lines = settings.rag_code_max_lines
        self._stack_max_frames = settings.rag_stack_max_frames

    def chunk(
        self,
        title: str,
        content: str,
        content_type: ContentType = ContentType.NORMAL_TEXT,
    ) -> List[DocumentChunk]:
        """
        将文档按内容类型分块。

        空内容返回空列表；极短内容直接作为单块返回。
        """
        if not content or not content.strip():
            logger.warning("文档 '%s' 内容为空，跳过分块", title)
            return []

        content = content.strip()

        # 根据内容类型分派到不同策略
        if content_type == ContentType.CODE_SNIPPET:
            chunks = self._chunk_code(title, content)
        elif content_type == ContentType.STACK_TRACE:
            chunks = self._chunk_stack_trace(title, content)
        else:
            chunks = self._chunk_normal_text(title, content)

        # 设置 total_chunks
        total = len(chunks)
        for i, c in enumerate(chunks):
            c.chunk_index = i
            c.total_chunks = total

        return chunks

    # ──────────────────────────────────────────────────────────
    # 分块策略实现
    # ──────────────────────────────────────────────────────────

    def _chunk_normal_text(self, title: str, content: str) -> List[DocumentChunk]:
        """
        普通文本分块策略：段落感知 + 滑动窗口。

        流程：
        1. 按双换行符拆分为段落
        2. 逐段落累积，直到超过 max_size
        3. 超限时在当前块尾部保留 overlap 字符作为下一块的前缀
        4. 确保每个块都 <= max_size（对超长段落做硬切分）
        """
        paragraphs = re.split(r"\n\s*\n", content)

        chunks: List[DocumentChunk] = []
        current_buf = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            candidate = f"{current_buf}\n\n{para}".strip() if current_buf else para

            if len(candidate) <= self._normal_max_size:
                current_buf = candidate
            else:
                # 先把当前缓冲区输出
                if current_buf:
                    chunks.append(
                        DocumentChunk(title=title, content=current_buf,
                                      content_type=ContentType.NORMAL_TEXT.value)
                    )

                # 如果单个段落就超限，做硬切分
                if len(para) > self._normal_max_size:
                    sub_chunks = self._hard_split(para, self._normal_max_size, self._normal_overlap)
                    for sc in sub_chunks[:-1]:
                        chunks.append(
                            DocumentChunk(title=title, content=sc,
                                          content_type=ContentType.NORMAL_TEXT.value)
                        )
                    current_buf = sub_chunks[-1]
                else:
                    current_buf = para

        # 输出尾部
        if current_buf:
            chunks.append(
                DocumentChunk(title=title, content=current_buf,
                              content_type=ContentType.NORMAL_TEXT.value)
            )

        return chunks if chunks else [
            DocumentChunk(title=title, content=content[:self._normal_max_size],
                          content_type=ContentType.NORMAL_TEXT.value)
        ]

    def _chunk_code(self, title: str, content: str) -> List[DocumentChunk]:
        """
        代码片段分块策略：按方法/函数边界分割。

        检测方法：以常见语言的方法签名模式为分界
        （Java: public/private/protected/static 开头的行）
        （Python: def/class 开头的行）

        如果找不到方法边界，退化为按行数硬切分。
        """
        lines = content.splitlines()

        if len(lines) <= self._code_max_lines:
            return [
                DocumentChunk(title=title, content=content,
                              content_type=ContentType.CODE_SNIPPET.value)
            ]

        # 方法边界检测正则
        method_boundary = re.compile(
            r"^(?:"
            r"\s*(?:public|private|protected|static|final|abstract|synchronized)\s+"  # Java
            r"|"
            r"\s*(?:def|class|async\s+def)\s+"  # Python
            r"|"
            r"\s*(?:func|fn|function)\s+"  # Go/Rust/JS
            r")"
        )

        # 找到所有方法边界行号
        boundaries: List[int] = [0]
        for i, line in enumerate(lines):
            if i > 0 and method_boundary.match(line):
                boundaries.append(i)

        # 按边界分块，每块不超过 max_lines
        chunks: List[DocumentChunk] = []
        start = 0

        for i in range(len(boundaries)):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1] if i + 1 < len(boundaries) else len(lines)

            # 如果当前段 + 上一块累积超过 max_lines，输出当前块
            if start < seg_start:
                block = "\n".join(lines[start:seg_start])
                if (seg_start - start) >= self._code_max_lines or i == len(boundaries) - 1:
                    chunks.append(
                        DocumentChunk(title=title, content=block,
                                      content_type=ContentType.CODE_SNIPPET.value)
                    )
                    start = seg_start

        # 处理剩余行
        if start < len(lines):
            remaining_lines = lines[start:]
            # 对超长剩余部分做按行切分
            for j in range(0, len(remaining_lines), self._code_max_lines):
                block = "\n".join(remaining_lines[j:j + self._code_max_lines])
                chunks.append(
                    DocumentChunk(title=title, content=block,
                                  content_type=ContentType.CODE_SNIPPET.value)
                )

        return chunks if chunks else [
            DocumentChunk(title=title, content=content,
                          content_type=ContentType.CODE_SNIPPET.value)
        ]

    def _chunk_stack_trace(self, title: str, content: str) -> List[DocumentChunk]:
        """
        堆栈分块策略：按 "Caused by" 边界分割。

        每个 Caused by 段独立成块，确保异常链的因果关系不被破坏。
        如果单个段帧数超过 max_frames，截断并添加省略提示。
        """
        # 按 "Caused by:" 拆分，保留拆分标记
        parts = re.split(r"(?=^Caused by:\s+)", content, flags=re.MULTILINE)

        chunks: List[DocumentChunk] = []

        for part in parts:
            part = part.strip()
            if not part:
                continue

            lines = part.splitlines()

            # 如果帧数超限，截断并标注
            if len(lines) > self._stack_max_frames + 2:  # +2 for header and margin
                truncated_lines = lines[: self._stack_max_frames + 2]
                truncated_lines.append(f"    ... ({len(lines) - self._stack_max_frames - 2} more lines truncated)")
                part = "\n".join(truncated_lines)

            chunks.append(
                DocumentChunk(title=title, content=part,
                              content_type=ContentType.STACK_TRACE.value)
            )

        return chunks if chunks else [
            DocumentChunk(title=title, content=content,
                          content_type=ContentType.STACK_TRACE.value)
        ]

    # ──────────────────────────────────────────────────────────
    # 通用工具方法
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _hard_split(text: str, max_size: int, overlap: int) -> List[str]:
        """
        对超长文本做硬切分，带重叠窗口。

        用于单个段落就超过 max_size 的极端情况。
        """
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + max_size
            chunks.append(text[start:end])
            start = end - overlap
            if start >= len(text):
                break
        return chunks
