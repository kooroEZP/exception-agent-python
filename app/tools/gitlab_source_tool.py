"""
GitLab 源码查询工具

根据异常堆栈中的类全限定名和方法名，从 GitLab 仓库中查找对应的 Java 源代码。
支持：
- 类名到文件路径的自动推断
- 方法级代码上下文提取
- 内部类名称处理（如 UserService$1 → UserService.java）
"""

import base64
import logging
import re
from typing import Optional
from urllib.parse import quote

import httpx
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


@tool
def search_source_code(class_name: str, method_name: str = "") -> str:
    """
    根据异常堆栈中的类全限定名和方法名，从GitLab源码仓库中查找对应的Java源代码。

    当需要分析异常发生的具体代码逻辑时使用此工具。

    Args:
        class_name: Java类的全限定名，如 com.example.service.UserService
        method_name: 异常堆栈中的方法名，如 processOrder（可选）

    Returns:
        该方法的源代码及上下文，包含行号标记
    """
    # 第一层：参数校验
    if not class_name or not class_name.strip():
        return "❌ 类名不能为空，请提供异常堆栈中的完整类名（如 com.example.service.UserService）"

    from app.config import settings

    gitlab_url = settings.gitlab_url
    gitlab_token = settings.gitlab_token
    project_id = settings.gitlab_project_id

    if not gitlab_token:
        return "⚠️ GitLab 访问令牌未配置（GITLAB_TOKEN），无法查询源码。请联系管理员配置。"

    class_name = class_name.strip()
    method_name = method_name.strip() if method_name else ""

    # 第二层：超时 + 重试
    for attempt in range(1, 3):
        try:
            # 1. 推断文件路径
            file_path = _class_name_to_path(class_name)
            logger.info("推断源码路径: %s -> %s", class_name, file_path)

            # 2. 从 GitLab 获取文件内容
            headers = {"PRIVATE-TOKEN": gitlab_token}

            file_content = None
            for branch in ["main", "master"]:
                resp = httpx.get(
                    f"{gitlab_url}/api/v4/projects/{project_id}/repository/files/{quote(file_path, safe='')}",
                    headers=headers,
                    params={"ref": branch},
                    timeout=10.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    raw_content = data.get("content", "")
                    file_content = base64.b64decode(raw_content).decode("utf-8")
                    break

            if file_content is None:
                return f"⚠️ 未能在 GitLab 中找到文件: {file_path}。该异常可能来自第三方库而非项目自身代码。"

            # 3. 提取方法上下文
            if method_name:
                method_context = _extract_method_context(file_content, method_name)
                if method_context:
                    return f"📁 文件: {file_path}\n📌 方法: {method_name}\n\n```java\n{method_context}\n```"

            # 4. 返回完整文件（截取前 200 行）
            lines = file_content.split("\n")
            max_lines = min(len(lines), 200)
            preview = "\n".join(lines[:max_lines])
            suffix = f"\n// ... 省略 {len(lines) - 200} 行 ..." if len(lines) > 200 else ""
            return f"📁 文件: {file_path} ({len(lines)} 行)\n\n```java\n{preview}{suffix}\n```"

        except httpx.TimeoutException:
            logger.warning("GitLab 查询第 %d 次超时", attempt)
        except Exception as exc:
            logger.error("GitLab 源码查询失败: %s", exc)
            if attempt >= 2:
                return f"⚠️ GitLab 源码查询失败: {exc}。请手动在 GitLab 中搜索类 {class_name}"

    # 第三层：降级兜底
    return "⚠️ GitLab 源码查询暂时不可用，请手动在 GitLab 中搜索相关代码。"


def _class_name_to_path(class_name: str) -> str:
    """
    将 Java 全限定类名转换为源码文件路径。
    com.example.service.UserService -> src/main/java/com/example/service/UserService.java
    处理内部类：UserService$1 -> UserService
    """
    clean_name = class_name.split("$")[0]
    return "src/main/java/" + clean_name.replace(".", "/") + ".java"


def _extract_method_context(file_content: str, method_name: str) -> Optional[str]:
    """
    从文件内容中提取指定方法及其上下文（前后各 5 行），最多 60 行。
    """
    lines = file_content.split("\n")
    target_line = -1

    for i, line in enumerate(lines):
        trimmed = line.strip()
        if (method_name + "(") in trimmed and not trimmed.startswith("//") and not trimmed.startswith("*"):
            target_line = i
            break

    if target_line == -1:
        return None

    start = max(0, target_line - 5)
    end = min(len(lines), target_line + 55)

    result_lines = []
    for i in range(start, end):
        marker = ">>>" if i == target_line else "   "
        result_lines.append(f"{marker} {i + 1:4d} | {lines[i]}")

    return "\n".join(result_lines)
