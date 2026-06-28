"""
应用配置模块
===============
使用 pydantic-settings 实现集中式配置管理，支持通过环境变量和 .env 文件覆盖默认值。
所有外部依赖（AI模型、Redis、MySQL）的连接参数均在此统一管理，
并提供工厂函数创建 LangChain 聊天模型、Embedding 模型和 Redis 客户端实例。

设计要点：
- 配置与业务逻辑解耦，便于在不同环境（开发/测试/生产）间切换
- 工厂函数延迟导入第三方库，避免模块加载时的循环依赖
- Redis Stack 使用二进制模式（decode_responses=False）以支持向量字节操作
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    全局配置类
    ----------
    字段优先级：环境变量 > .env 文件 > 默认值
    通过 alias 机制同时支持大写环境变量名，保持与 Docker/CI 配置的兼容性。
    """

    # ===== 服务配置 =====
    server_host: str = Field(default="0.0.0.0", alias="SERVER_HOST")
    server_port: int = Field(default=8080, alias="SERVER_PORT")

    # ===== AI 模型配置（兼容 OpenAI 协议）=====
    # 支持任何 OpenAI 兼容的 API 端点（如 Azure OpenAI、DeepSeek、豆包等）
    ai_base_url: str = Field(default="https://api.openai.com/v1", alias="AI_BASE_URL")
    ai_api_key: str = Field(default="sk-placeholder", alias="AI_API_KEY")
    ai_model_name: str = Field(default="gpt-4o-mini", alias="AI_MODEL_NAME")
    ai_embedding_model: str = Field(default="text-embedding-ada-002", alias="AI_EMBEDDING_MODEL")
    ai_temperature: float = Field(default=0.3, alias="AI_TEMPERATURE")
    ai_max_tokens: int = Field(default=4096, alias="AI_MAX_TOKENS")

    # ===== Redis Stack 配置（用于向量检索）=====
    redis_stack_host: str = Field(default="localhost", alias="REDIS_STACK_HOST")
    redis_stack_port: int = Field(default=6380, alias="REDIS_STACK_PORT")
    redis_stack_password: str = Field(default="", alias="REDIS_STACK_PASSWORD")

    # ===== Redis 配置（用于会话管理和限流，可与 Redis Stack 共用）=====
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6380, alias="REDIS_PORT")

    # ===== MySQL 配置 =====
    mysql_host: str = Field(default="localhost", alias="MYSQL_HOST")
    mysql_port: int = Field(default=3306, alias="MYSQL_PORT")
    mysql_user: str = Field(default="admin", alias="MYSQL_USER")
    mysql_password: str = Field(default="admin123456", alias="MYSQL_PASSWORD")
    mysql_database: str = Field(default="mydb", alias="MYSQL_DATABASE")

    # ===== RAG（检索增强生成）配置 =====
    rag_keyword_weight: float = 0.3
    rag_vector_weight: float = 0.7
    rag_enable_reranking: bool = True
    rag_normal_chunk_size: int = 500
    rag_normal_overlap: int = 50
    rag_code_max_lines: int = 80
    rag_stack_max_frames: int = 30

    # ===== 会话管理配置 =====
    session_max_messages: int = 20
    session_max_tokens: int = 8000
    session_ttl: int = 86400

    # ===== 限流配置 =====
    rate_limit_rpm: int = 30

    # ===== Embedding 配置 =====
    embedding_dim: int = 1024
    embedding_provider: str = Field(default="ollama", alias="EMBEDDING_PROVIDER")  # "ollama" or "openai"
    ollama_url: str = Field(default="http://localhost:11434", alias="OLLAMA_URL")
    ollama_embedding_model: str = Field(default="qwen3-embedding:0.6b", alias="OLLAMA_EMBEDDING_MODEL")

    # ===== GitLab 源码查询配置 =====
    gitlab_url: str = Field(default="http://localhost:8929", alias="GITLAB_URL")
    gitlab_token: str = Field(default="", alias="GITLAB_TOKEN")
    gitlab_project_id: str = Field(default="1", alias="GITLAB_PROJECT_ID")

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


# 全局配置单例
settings = Settings()


# ============================================================
# 工厂函数：延迟导入第三方库，避免模块级别的循环依赖
# ============================================================

def get_chat_model():
    """创建 LangChain ChatOpenAI 实例（兼容OpenAI协议的任意API端点）"""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        base_url=settings.ai_base_url,
        api_key=settings.ai_api_key,
        model=settings.ai_model_name,
        temperature=settings.ai_temperature,
        max_tokens=settings.ai_max_tokens,
        timeout=60,
    )


def get_embedding_model():
    """创建嵌入模型（支持 Ollama 本地模型）"""
    if settings.embedding_provider == "ollama":
        from app.rag.ollama_embedding import OllamaEmbeddingClient
        return OllamaEmbeddingClient(
            base_url=settings.ollama_url,
            model=settings.ollama_embedding_model,
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            base_url=settings.ai_base_url,
            api_key=settings.ai_api_key,
            model=settings.ai_embedding_model,
        )


def get_redis_client():
    """创建 Redis 客户端（文本模式，用于会话存储和限流计数）"""
    from redis import Redis
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_stack_password or None,
        decode_responses=True,
        socket_timeout=5,
    )


def get_redis_stack_client():
    """创建 Redis Stack 客户端（二进制模式，专用于向量检索操作）"""
    from redis import Redis
    return Redis(
        host=settings.redis_stack_host,
        port=settings.redis_stack_port,
        password=settings.redis_stack_password or None,
        decode_responses=False,
        socket_timeout=5,
    )
