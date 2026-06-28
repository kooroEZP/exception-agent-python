"""
Java 异常堆栈状态机解析器

设计决策：
- 采用有限状态机（FSM）逐行解析，比纯正则更鲁棒，能处理乱序/残缺堆栈
- 状态转换明确：IDLE -> HEADER -> STACK_FRAMES -> (CAUSED_BY / SUPPRESSED / ELLIPSIS)
- 应用帧判定通过前缀黑名单实现，覆盖主流 Java 框架包名
- 对畸形输入做 best-effort 解析，不抛异常，保证服务可用性
"""

from __future__ import annotations

import logging
import re
from enum import Enum, auto
from typing import List, Optional

from app.models.schemas import CausedByInfo, ExceptionInfo, StackFrame

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 状态枚举
# ──────────────────────────────────────────────────────────────


class ParserState(Enum):
    """解析器状态，控制状态机的合法转换"""

    IDLE = auto()          # 初始状态，等待异常头行
    HEADER = auto()        # 已识别异常头行，准备读取堆栈帧
    STACK_FRAMES = auto()  # 正在解析 "at ..." 堆栈帧
    CAUSED_BY = auto()     # 遇到 "Caused by:" 行
    SUPPRESSED = auto()    # 遇到 "Suppressed:" 段
    ELLIPSIS = auto()      # 遇到 "... N more" 省略行


# ──────────────────────────────────────────────────────────────
# 正则模式（预编译，避免重复开销）
# ──────────────────────────────────────────────────────────────

# 异常头行 —— 严格模式：类名必须以常见异常后缀结尾
_EXCEPTION_HEADER_STRICT = re.compile(
    r"^([\w.$]*(?:Exception|Error|Throwable|Failure)(?:\$[\w]+)*)(?::\s*(.*))?$"
)

# 异常头行 —— 宽松模式：兜底匹配任何以 Exception/Error/Throwable 结尾的行
_EXCEPTION_HEADER_LOOSE = re.compile(
    r"^(.+Exception|.+Error|.+Throwable):?\s*(.*)$"
)

# 堆栈帧：at com.example.Class.method(File.java:42)
_STACK_FRAME = re.compile(
    r"^\s+at\s+([\w.$]+)\.([\w$]+)\(([^:)]+)?(?::(\d+))?\)"
)

# Caused by 行
_CAUSED_BY = re.compile(
    r"^Caused by:\s+([\w.$]*)(?::\s*(.*))?$"
)

# Suppressed 段
_SUPPRESSED = re.compile(
    r"^\s+Suppressed:\s+.*"
)

# 省略行：... 15 more
_ELLIPSIS = re.compile(
    r"^\s+\.\.\.\s+(\d+)\s+more"
)

# 原生方法标记
_NATIVE_METHOD_PATTERN = re.compile(r"Native Method")

# ──────────────────────────────────────────────────────────────
# 应用帧判定黑名单
# ──────────────────────────────────────────────────────────────

# 这些包前缀属于框架/SDK 代码，通常不是用户业务代码
_FRAMEWORK_PREFIXES: tuple[str, ...] = (
    "java.",
    "javax.",
    "sun.",
    "jdk.",
    "org.apache.",
    "org.springframework.",
    "com.google.",
    "io.netty.",
    "reactor.",
    "com.mysql.",
    "org.mybatis.",
)


def _is_application_frame(class_name: str) -> bool:
    """
    判断堆栈帧是否属于用户应用代码。

    策略：如果类名以已知框架包前缀开头，则认为是框架帧；
    否则视为应用帧。简单高效，误判率可接受。
    """
    return not class_name.startswith(_FRAMEWORK_PREFIXES)


# ──────────────────────────────────────────────────────────────
# 解析器主体
# ──────────────────────────────────────────────────────────────


class ExceptionStackParser:
    """
    Java 异常堆栈状态机解析器。

    使用方式：
        parser = ExceptionStackParser()
        info = parser.parse(stack_trace_text)

    线程安全：解析器无状态，可安全地在多线程中共享同一实例。
    """

    def parse(self, stack_trace: str) -> ExceptionInfo:
        """
        解析 Java 异常堆栈文本，返回结构化的 ExceptionInfo。

        处理流程：
        1. 逐行扫描，根据当前状态和行内容决定状态转换
        2. 提取异常类型、消息、调用栈、Caused by 链
        3. 对每一帧标记是否为应用代码帧
        4. 返回完整解析结果

        对畸形输入做 best-effort 处理：
        - 空输入 -> 返回空 ExceptionInfo
        - 无法识别头行 -> 尝试宽松匹配
        - 中间出现乱行 -> 跳过并继续
        """
        if not stack_trace or not stack_trace.strip():
            logger.warning("收到空堆栈文本，返回空解析结果")
            return ExceptionInfo(
                exception_type="Unknown",
                message=None,
                raw_text=stack_trace,
            )

        # ── 状态机初始化 ──
        state = ParserState.IDLE

        # 顶层异常信息
        exception_type: str = "Unknown"
        message: Optional[str] = None
        call_stack: List[StackFrame] = []

        # Caused by 链
        caused_by_chain: List[CausedByInfo] = []

        # 当前正在构建的 Caused by 段
        current_caused_by: Optional[_CausedByBuffer] = None

        lines = stack_trace.strip().splitlines()

        for line_no, raw_line in enumerate(lines, start=1):
            line = raw_line.rstrip()
            if not line.strip():
                # 空行：在 STACK_FRAMES 状态下视为段落分隔，不重置状态
                continue

            # ── 尝试匹配各种模式 ──
            caused_match = _CAUSED_BY.match(line)
            frame_match = _STACK_FRAME.match(line)
            suppressed_match = _SUPPRESSED.match(line)
            ellipsis_match = _ELLIPSIS.match(line)
            header_match = (
                _EXCEPTION_HEADER_STRICT.match(line.strip())
                or _EXCEPTION_HEADER_LOOSE.match(line.strip())
            )

            # ── 状态转换逻辑 ──

            if caused_match:
                # 遇到新的 Caused by —— 先收尾前一个
                if current_caused_by is not None:
                    caused_by_chain.append(current_caused_by.to_info())

                cb_type = caused_match.group(1) or "Unknown"
                cb_msg = caused_match.group(2)
                current_caused_by = _CausedByBuffer(
                    exception_type=cb_type,
                    message=cb_msg,
                )
                state = ParserState.CAUSED_BY
                continue

            if suppressed_match:
                # Suppressed 段：跳过，不参与主链分析
                state = ParserState.SUPPRESSED
                continue

            if state == ParserState.SUPPRESSED:
                # Suppressed 段内的帧和省略行一律跳过
                if frame_match or ellipsis_match:
                    continue
                # 如果遇到新的 Caused by 或异常头行，退出 Suppressed 状态
                # （fall through 到下面的逻辑）
                state = ParserState.STACK_FRAMES

            if frame_match:
                frame = self._parse_frame(frame_match)
                if state in (ParserState.HEADER, ParserState.STACK_FRAMES):
                    call_stack.append(frame)
                    state = ParserState.STACK_FRAMES
                elif state == ParserState.CAUSED_BY:
                    # Caused by 后的第一帧
                    if current_caused_by is not None and current_caused_by.first_frame is None:
                        current_caused_by.first_frame = frame
                    current_caused_by.frames.append(frame)
                    state = ParserState.STACK_FRAMES
                elif state == ParserState.ELLIPSIS:
                    # 省略号后继续的帧，归入当前上下文
                    if current_caused_by is not None:
                        current_caused_by.frames.append(frame)
                    else:
                        call_stack.append(frame)
                    state = ParserState.STACK_FRAMES
                else:
                    # IDLE 状态下直接出现帧（无头行的异常堆栈），best-effort 收录
                    call_stack.append(frame)
                    state = ParserState.STACK_FRAMES
                continue

            if ellipsis_match:
                state = ParserState.ELLIPSIS
                continue

            if header_match and state in (ParserState.IDLE,):
                # 仅在 IDLE 状态下接受异常头行，避免把嵌套消息误识别为新异常
                exception_type = header_match.group(1).strip()
                msg_text = header_match.group(2)
                message = msg_text.strip() if msg_text else None
                state = ParserState.HEADER
                continue

            # ── 无法识别的行：记录日志并跳过 ──
            if state == ParserState.IDLE and line_no <= 3:
                # 前几行无法识别 —— 可能是日志前缀（时间戳、线程名等）
                # 尝试从中提取异常信息
                extracted = self._try_extract_from_log_line(line)
                if extracted:
                    exception_type, message = extracted
                    state = ParserState.HEADER
                    continue

            logger.debug("跳过无法识别的行 %d: %s", line_no, line[:120])

        # ── 收尾：最后一个 Caused by 段 ──
        if current_caused_by is not None:
            caused_by_chain.append(current_caused_by.to_info())

        # ── 构建顶层帧引用 ──
        top_frame = call_stack[0] if call_stack else None

        # ── 如果始终没找到异常头行，尝试从 Caused by 链中推断 ──
        if exception_type == "Unknown" and caused_by_chain:
            first_cb = caused_by_chain[0]
            exception_type = first_cb.exception_type
            message = first_cb.message

        return ExceptionInfo(
            exception_type=exception_type,
            message=message,
            top_frame=top_frame,
            call_stack=call_stack,
            caused_by_chain=caused_by_chain,
            raw_text=stack_trace,
        )

    # ──────────────────────────────────────────────────────────
    # 内部辅助方法
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _parse_frame(match: re.Match) -> StackFrame:
        """
        从正则匹配结果构建 StackFrame。

        特殊处理：
        - Native Method: line_number 保持 -1，file_name 为 "Native Method"
        - Unknown Source: line_number 保持 -1
        """
        full_class = match.group(1)  # e.g. com.example.MyClass
        method = match.group(2)      # e.g. myMethod
        source = match.group(3)      # e.g. MyClass.java 或 Native Method
        line_no_str = match.group(4) # e.g. 42

        # 拆分外部类名：取最后一个 '.' 前的部分作为 class_name
        # 对于内部类 com.example.Outer$Inner，保留完整路径
        class_name = full_class

        # 处理文件名为 Native Method / Unknown Source 的情况
        file_name: Optional[str] = source
        line_number: int = -1

        if source and _NATIVE_METHOD_PATTERN.search(source):
            file_name = "Native Method"
            line_number = -1
        elif source and source.strip().lower() == "unknown source":
            file_name = "Unknown Source"
            line_number = -1
        elif line_no_str:
            try:
                line_number = int(line_no_str)
            except ValueError:
                line_number = -1

        return StackFrame(
            class_name=class_name,
            method_name=method,
            file_name=file_name,
            line_number=line_number,
            application_frame=_is_application_frame(class_name),
        )

    @staticmethod
    def _try_extract_from_log_line(line: str) -> Optional[tuple[str, Optional[str]]]:
        """
        尝试从日志前缀行中提取异常信息。

        许多生产环境日志会在异常前加上时间戳、线程名等前缀，例如：
        "2024-01-15 10:30:45 [main] ERROR - java.lang.RuntimeException: boom"

        此方法尝试在这些前缀后面找到异常头行模式。
        """
        # 在行中搜索异常类名模式
        search_match = _EXCEPTION_HEADER_STRICT.search(line)
        if not search_match:
            search_match = _EXCEPTION_HEADER_LOOSE.search(line)
        if search_match:
            exc_type = search_match.group(1).strip()
            msg = search_match.group(2)
            return exc_type, (msg.strip() if msg else None)
        return None


class _CausedByBuffer:
    """
    内部缓冲区，在解析过程中临时收集 Caused by 段的信息。

    解析完成后通过 to_info() 转换为 CausedByInfo 模型。
    """

    __slots__ = ("exception_type", "message", "first_frame", "frames")

    def __init__(
        self,
        exception_type: str,
        message: Optional[str] = None,
    ) -> None:
        self.exception_type = exception_type
        self.message = message
        self.first_frame: Optional[StackFrame] = None
        self.frames: List[StackFrame] = []

    def to_info(self) -> CausedByInfo:
        return CausedByInfo(
            exception_type=self.exception_type,
            message=self.message,
            first_frame=self.first_frame,
        )
