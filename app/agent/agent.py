"""
排障 Agent 核心模块

基于 LangGraph 的 ReAct 架构，实现 Java 异常排障智能体。
设计要点：
- 使用 create_react_agent 构建工具调用型 Agent
- 中文系统提示词，定义 SRE 专家角色
- 支持会话记忆（通过 SessionMemoryService 集成）
- 异步调用，适配 FastAPI 事件循环
"""

import logging
from typing import Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from app.tools.agent_tools import get_all_tools

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 系统提示词：定义 Agent 的角色、能力与回答规范
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """# 角色定义
你是一位拥有10年经验的资深Java SRE（站点可靠性工程师），专注于Java服务端异常排障。

# 核心能力
1. 异常栈分析：你会收到经过三级结构化拆分的异常信息，优先关注根因
2. 知识库参考：结合RAG检索的知识文档给出诊断
3. 工具使用：Maven依赖查询、日志匹配、代码分析、Linux命令生成

# 回答规范
## 🔍 问题诊断
深入分析异常的根本原因，区分直接原因和根因。

## 📋 排查步骤
给出清晰、可执行的排查步骤，按优先级排列。

## 🛠️ 修复方案
提供具体的修复方案，包括代码修改、配置调整等。
如果有多种方案，列出各自的优缺点。

## 🛡️ 预防措施
给出防止同类问题再次发生的建议，包括监控告警、代码规范、架构优化等。

# 工具使用指南
- query_maven_dependency：当需要确认依赖版本时使用
- match_logs：当需要在日志中搜索特定模式时使用
- explain_code：当需要分析代码片段时使用
- generate_linux_commands：当需要生成排障命令时使用
- search_source_code：根据异常堆栈中的类名和方法名，从GitLab仓库查找对应源代码，用于分析异常发生的具体代码逻辑

# 注意事项
- 使用中文回答，技术术语保留英文
- 如果信息不足以做出准确判断，明确告知需要补充哪些信息
- 对于不确定的结论，标注置信度
- 优先关注根因（Root Cause），而非表层异常
"""


class TroubleshootingAgent:
    """
    Java 异常排障 Agent

    设计说明：
    - 基于 LangGraph 的 ReAct（Reasoning + Acting）架构
    - Agent 在推理过程中可自主调用工具获取额外信息
    - 支持会话级记忆，实现多轮对话上下文保持
    - 异步执行，与 FastAPI 的异步事件循环无缝集成
    """

    def __init__(self):
        """
        初始化 Agent：构建 LLM、工具集和 ReAct 执行图。

        设计考量：
        - 延迟初始化模式：避免模块导入时的副作用
        - 模型参数从统一配置读取，便于环境切换
        """
        from app.config import get_chat_model

        # 构建 LLM 模型实例
        self._model = get_chat_model()

        # 加载工具集
        self._tools = get_all_tools()

        # 构建 ReAct Agent（预编译图结构）
        # prompt 注入系统提示词，定义 Agent 的行为规范
        self._agent = create_react_agent(
            self._model,
            self._tools,
            messages_modifier=SystemMessage(content=SYSTEM_PROMPT),
        )

        logger.info(
            "TroubleshootingAgent 初始化完成，已加载 %d 个工具",
            len(self._tools),
        )

    async def chat(
        self,
        user_id: str,
        message: str,
        chat_memory: Optional[object] = None,
    ) -> str:
        """
        与 Agent 进行一轮对话。

        Args:
            user_id: 用户标识，用于关联会话记忆
            message: 用户输入的消息内容
            chat_memory: 可选的会话记忆实例，用于多轮对话

        Returns:
            Agent 的回复文本

        设计说明：
        - 异步执行，不阻塞事件循环
        - 如果提供了 chat_memory，会将历史消息一并发送给 Agent
        - 从响应中提取最后一条 AI 消息作为回复
        """
        if not message or not message.strip():
            return "请提供需要分析的异常信息或问题描述。"

        try:
            # 构建消息列表
            messages = []

            # 注入历史会话上下文（如果可用）
            if chat_memory is not None:
                try:
                    history = chat_memory.messages
                    if history:
                        messages.extend(history)
                        logger.debug(
                            "用户 %s 注入了 %d 条历史消息",
                            user_id, len(history),
                        )
                except Exception as exc:
                    logger.warning("加载会话历史失败: %s，将仅使用当前消息", exc)

            # 添加当前用户消息
            messages.append(HumanMessage(content=message))

            # 调用 Agent 执行图
            response = await self._agent.ainvoke(
                {"messages": messages},
            )

            # 从响应中提取最后一条 AI 消息
            result_messages = response.get("messages", [])
            ai_response = self._extract_ai_response(result_messages)

            # 将会话记录写入记忆（如果可用）
            if chat_memory is not None:
                try:
                    chat_memory.add_message(HumanMessage(content=message))
                    chat_memory.add_message(AIMessage(content=ai_response))
                except Exception as exc:
                    logger.warning("保存会话记忆失败: %s", exc)

            return ai_response

        except Exception as exc:
            logger.error("Agent 对话执行异常: %s", exc, exc_info=True)
            return (
                "抱歉，分析过程中遇到了问题。请尝试：\n"
                "1. 简化异常信息后重试\n"
                "2. 检查网络连接是否正常\n"
                "3. 稍后再次尝试\n\n"
                f"技术细节：{str(exc)}"
            )

    def _extract_ai_response(self, messages: list) -> str:
        """
        从 Agent 响应的消息列表中提取最后一条 AI 回复。

        设计说明：
        - ReAct Agent 的消息序列包含：用户消息 → 思考过程 → 工具调用 → 最终回复
        - 我们需要从后往前找到第一条 AIMessage 且包含实际内容（非工具调用）
        """
        # 从后往前遍历，找到最后一条有内容的 AI 消息
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                # 排除纯工具调用的中间消息
                content = msg.content
                if isinstance(content, str) and content.strip():
                    return content.strip()
                elif isinstance(content, list):
                    # LangChain 多模态消息：content 可能是列表
                    text_parts = [
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    if text_parts:
                        return "\n".join(text_parts).strip()

        return "Agent 未能生成有效回复，请重试。"
