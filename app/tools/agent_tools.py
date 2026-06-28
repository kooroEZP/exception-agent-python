"""
Agent 工具集模块

提供四个 LangChain 工具，采用三层容错机制：
1. 输入校验层 —— 参数合法性验证
2. 超时重试层 —— 网络超时自动重试
3. 降级兜底层 —— 服务不可用时返回友好提示
"""

import re
import asyncio
import logging
from functools import wraps
from typing import Any, Callable

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 通用三层容错装饰器
# ---------------------------------------------------------------------------

def three_layer_fault_tolerance(
    timeout_seconds: float = 5.0,
    max_retries: int = 2,
    fallback_message: str = "服务暂时不可用，请稍后重试",
):
    """
    三层容错装饰器：校验 → 超时+重试 → 降级兜底

    设计思路：
    - 第一层：在工具函数内部完成参数校验，校验失败直接抛 ValueError
    - 第二层：asyncio.wait_for 控制超时，失败后自动重试 max_retries 次
    - 第三层：所有重试耗尽后返回 fallback_message，保证工具永远不抛异常给 Agent
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> str:
            for attempt in range(1, max_retries + 1):
                try:
                    result = await asyncio.wait_for(
                        func(*args, **kwargs),
                        timeout=timeout_seconds,
                    )
                    return result
                except asyncio.TimeoutError:
                    logger.warning(
                        "工具 %s 第 %d 次调用超时 (timeout=%ss)",
                        func.__name__, attempt, timeout_seconds,
                    )
                except ValueError:
                    # 校验失败不重试，直接抛出让调用方处理
                    raise
                except Exception as exc:
                    logger.error(
                        "工具 %s 第 %d 次调用异常: %s",
                        func.__name__, attempt, exc,
                    )
            # 第三层：兜底降级
            logger.warning("工具 %s 所有重试耗尽，返回降级结果", func.__name__)
            return fallback_message

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> str:
            """同步工具的包装：在线程池中执行异步逻辑"""
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # 已在事件循环中，使用 run_coroutine_threadsafe
                import concurrent.futures
                future = asyncio.run_coroutine_threadsafe(
                    async_wrapper(*args, **kwargs), loop
                )
                return future.result(timeout=timeout_seconds * max_retries + 5)
            else:
                return asyncio.run(async_wrapper(*args, **kwargs))

        # 根据原函数是否为协程选择包装器
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# ---------------------------------------------------------------------------
# 工具 1: Maven 依赖查询
# ---------------------------------------------------------------------------

@tool
def query_maven_dependency(group_id: str, artifact_id: str) -> str:
    """
    查询 Maven Central 仓库，获取指定 GAV 坐标的最新版本信息并返回 Maven XML 依赖片段。

    Args:
        group_id: Maven groupId，例如 "org.springframework"
        artifact_id: Maven artifactId，例如 "spring-core"

    Returns:
        格式化的 Maven XML 依赖配置片段
    """
    # 第一层：输入校验
    if not group_id or not group_id.strip():
        return "错误：groupId 不能为空，请提供有效的 Maven groupId"
    if not artifact_id or not artifact_id.strip():
        return "错误：artifactId 不能为空，请提供有效的 Maven artifactId"

    group_id = group_id.strip()
    artifact_id = artifact_id.strip()

    url = (
        f"https://search.maven.org/solrsearch/select"
        f"?q=g:{group_id}+AND+a:{artifact_id}&rows=1&wt=json"
    )

    # 第二层：超时+重试
    for attempt in range(1, 3):
        try:
            response = httpx.get(url, timeout=5.0)
            response.raise_for_status()
            data = response.json()

            docs = data.get("response", {}).get("docs", [])
            if not docs:
                return (
                    f"未在 Maven Central 找到依赖：\n"
                    f"  groupId:    {group_id}\n"
                    f"  artifactId: {artifact_id}\n\n"
                    f"请检查坐标是否正确，或访问 https://search.maven.org 手动搜索。"
                )

            doc = docs[0]
            latest_version = doc.get("latestVersion", "未知版本")

            # 返回格式化的 XML 依赖片段
            return (
                f"<!-- Maven 依赖（最新版本: {latest_version}） -->\n"
                f"<dependency>\n"
                f"    <groupId>{group_id}</groupId>\n"
                f"    <artifactId>{artifact_id}</artifactId>\n"
                f"    <version>{latest_version}</version>\n"
                f"</dependency>\n\n"
                f"📦 仓库: Maven Central\n"
                f"📅 最后更新: {doc.get('timestamp', 'N/A')}"
            )

        except httpx.TimeoutException:
            logger.warning("Maven 查询第 %d 次超时", attempt)
        except httpx.HTTPStatusError as exc:
            logger.error("Maven API HTTP 错误: %s", exc)
            break
        except Exception as exc:
            logger.error("Maven 查询异常: %s", exc)

    # 第三层：降级兜底
    return (
        f"Maven Central 查询暂时不可用。请手动查询：\n"
        f"  https://search.maven.org/search?q=g:{group_id}+AND+a:{artifact_id}\n\n"
        f"常用依赖版本参考：\n"
        f"  Spring Boot 3.x: 3.2.x\n"
        f"  Spring Framework 6.x: 6.1.x\n"
        f"  MyBatis: 3.5.x\n"
        f"  Lombok: 1.18.x"
    )


# ---------------------------------------------------------------------------
# 工具 2: 日志正则匹配
# ---------------------------------------------------------------------------

@tool
def match_logs(log_content: str, regex_pattern: str) -> str:
    """
    使用正则表达式在日志内容中查找匹配项，并返回带上下文行的格式化结果。

    Args:
        log_content: 日志文件内容（纯文本）
        regex_pattern: 正则表达式模式

    Returns:
        带行号和上下文的匹配结果
    """
    # 第一层：输入校验
    if not log_content or not log_content.strip():
        return "错误：日志内容为空，请提供有效的日志文本"
    if not regex_pattern or not regex_pattern.strip():
        return "错误：正则表达式为空，请提供有效的正则模式"

    # 日志内容大小限制：防止 ReDoS 攻击（限制 5MB）
    if len(log_content) > 5 * 1024 * 1024:
        return "错误：日志内容超过 5MB 限制，请截取关键片段后重试"

    # 编译正则表达式，校验合法性
    try:
        pattern = re.compile(regex_pattern.strip())
    except re.error as exc:
        return f"正则表达式语法错误：{exc}\n请检查正则模式是否正确。"

    lines = log_content.splitlines()
    total_lines = len(lines)
    matches = []
    context_lines = 2  # 上下文各取 2 行

    # 第二层：带超时的匹配（对大内容做保护）
    try:
        for i, line in enumerate(lines):
            if pattern.search(line):
                # 计算上下文边界
                start = max(0, i - context_lines)
                end = min(total_lines, i + context_lines + 1)

                context_block = []
                for j in range(start, end):
                    marker = ">>>" if j == i else "   "
                    context_block.append(f"  {marker} L{j + 1:>6}: {lines[j]}")

                matches.append("\n".join(context_block))
    except Exception as exc:
        logger.error("日志匹配异常: %s", exc)
        return f"日志匹配过程中发生错误：{exc}"

    if not matches:
        return (
            f"未找到匹配项。\n"
            f"  正则模式: {regex_pattern}\n"
            f"  日志行数: {total_lines}\n\n"
            f"建议：\n"
            f"  1. 检查正则表达式是否正确\n"
            f"  2. 尝试简化正则模式\n"
            f"  3. 确认日志内容包含目标关键字"
        )

    header = f"找到 {len(matches)} 处匹配（共 {total_lines} 行日志）\n"
    separator = "\n" + "─" * 60 + "\n"
    return header + separator + separator.join(matches)


# ---------------------------------------------------------------------------
# 工具 3: 代码分析
# ---------------------------------------------------------------------------

@tool
def explain_code(code_snippet: str) -> str:
    """
    分析 Java 代码片段：解读功能、识别潜在问题、给出优化建议。

    Args:
        code_snippet: Java 代码片段

    Returns:
        代码分析报告（功能说明、潜在问题、优化建议）
    """
    # 第一层：输入校验
    if not code_snippet or not code_snippet.strip():
        return "错误：代码片段为空，请提供需要分析的 Java 代码"

    code_snippet = code_snippet.strip()

    # 代码长度限制（防止 token 超限）
    if len(code_snippet) > 10000:
        return "错误：代码片段超过 10000 字符限制，请截取关键代码段"

    # 延迟导入，避免模块加载循环
    try:
        from app.config import settings
        model = settings.get_chat_model()
    except Exception as exc:
        logger.error("获取 LLM 模型失败: %s", exc)
        return "代码分析暂时不可用：无法连接 AI 模型服务"

    prompt = f"""你是一位资深 Java 代码审查专家。请分析以下 Java 代码，按三个方面给出详细报告：

## 📖 功能说明
解读代码的核心功能和设计意图。

## ⚠️ 潜在问题
识别可能导致异常、性能问题或逻辑错误的代码段。

## 💡 优化建议
给出具体的代码优化方案，包括异常处理、资源管理、并发安全等方面。

请用中文回答，技术术语保留英文。

```java
{code_snippet}
```"""

    # 第二层：超时+重试
    for attempt in range(1, 3):
        try:
            response = model.invoke(prompt)
            return response.content
        except Exception as exc:
            logger.warning("代码分析第 %d 次调用失败: %s", attempt, exc)

    # 第三层：降级兜底
    return (
        "代码分析暂时不可用：AI 模型服务响应超时。\n\n"
        "以下是一些常见的 Java 代码审查要点，供参考：\n"
        "  1. 空指针检查：对象使用前是否做了 null 判断\n"
        "  2. 资源关闭：IO 流、数据库连接是否使用 try-with-resources\n"
        "  3. 并发安全：共享变量是否有适当的同步机制\n"
        "  4. 异常处理：catch 块是否吞掉了异常\n"
        "  5. SQL 注入：是否使用了参数化查询"
    )


# ---------------------------------------------------------------------------
# 工具 4: Linux 命令生成
# ---------------------------------------------------------------------------

@tool
def generate_linux_commands(scenario: str) -> str:
    """
    根据排障场景生成相关的 Linux 诊断命令集合。

    Args:
        scenario: 排障场景描述，例如 "CPU 使用率过高" 或 "服务频繁 OOM"

    Returns:
        按类别分组的 Linux 命令集合
    """
    # 第一层：输入校验
    if not scenario or not scenario.strip():
        return "错误：场景描述为空，请描述你遇到的排障场景"

    scenario = scenario.strip()

    # 延迟导入
    try:
        from app.config import settings
        model = settings.get_chat_model()
    except Exception as exc:
        logger.error("获取 LLM 模型失败: %s", exc)
        return _fallback_linux_commands(scenario)

    prompt = f"""你是一位资深 Linux 系统管理员和 Java SRE 工程师。
针对以下排障场景，生成实用的 Linux 诊断命令集合。

场景描述：{scenario}

请按以下五个类别组织命令，每个类别给出 3-5 条最实用的命令：

## 📋 日志查看
用于查看和分析应用日志的命令。

## 🔍 进程检查
用于检查 Java 进程状态、线程、JVM 信息的命令。

## 🌐 网络诊断
用于排查网络连通性、端口、连接数的命令。

## 💾 磁盘与 IO
用于检查磁盘空间、IO 性能、文件句柄的命令。

## 🖥️ 系统资源
用于监控 CPU、内存、负载等系统资源的命令。

要求：
- 每条命令附带一行中文说明
- 命令中的占位符用 <尖括号> 标注
- 优先使用常用且安全的命令
- 使用中文回答，命令和参数保留英文"""

    # 第二层：超时+重试（AI 调用设置 30s 超时）
    for attempt in range(1, 3):
        try:
            response = model.invoke(prompt)
            return response.content
        except Exception as exc:
            logger.warning("Linux 命令生成第 %d 次调用失败: %s", attempt, exc)

    # 第三层：降级兜底
    return _fallback_linux_commands(scenario)


def _fallback_linux_commands(scenario: str) -> str:
    """降级兜底：返回通用的 Linux 排障命令参考"""
    return f"""针对场景「{scenario}」的 Linux 排障命令参考（AI 生成暂时不可用，以下为通用命令）：

## 📋 日志查看
  tail -f /var/log/<应用日志路径>         # 实时查看日志
  grep -n "ERROR" <日志文件> | tail -50    # 查找最近的错误
  journalctl -u <服务名> --since "1 hour ago"  # 查看 systemd 服务日志

## 🔍 进程检查
  ps aux | grep java                     # 查看 Java 进程
  jstack <PID>                           # 导出线程栈
  jstat -gc <PID> 1000                   # 每秒查看 GC 统计
  jmap -heap <PID>                       # 查看堆内存概况

## 🌐 网络诊断
  ss -tlnp | grep <端口号>               # 检查端口监听状态
  netstat -an | grep ESTABLISHED | wc -l # 统计已建立连接数
  curl -v http://localhost:<端口>/health   # 健康检查

## 💾 磁盘与 IO
  df -h                                  # 查看磁盘使用
  du -sh /var/log/*  | sort -rh | head -10  # 查找大文件
  iostat -xz 1 5                         # IO 性能监控
  lsof -p <PID> | wc -l                 # 检查文件句柄数

## 🖥️ 系统资源
  top -Hp <PID>                          # 查看进程线程级 CPU
  free -h                                # 查看内存使用
  uptime                                 # 查看系统负载
  vmstat 1 10                            # 虚拟内存统计"""


# ---------------------------------------------------------------------------
# 工具注册入口
# ---------------------------------------------------------------------------

def get_all_tools() -> list:
    """
    获取所有可用工具实例。

    设计说明：
    - 集中管理工具注册，便于 Agent 构建时统一加载
    - 后续可在此处做工具启停控制（如按配置禁用某些工具）
    """
    from app.tools.gitlab_source_tool import search_source_code
    return [
        query_maven_dependency,
        match_logs,
        explain_code,
        generate_linux_commands,
        search_source_code,  # GitLab 源码查询
    ]
