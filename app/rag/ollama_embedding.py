"""
Ollama 嵌入模型客户端

通过 Ollama 本地运行的嵌入模型（如 qwen3-embedding:0.6b）将文本转换为向量表示。
使用 Ollama 的 /api/embed 接口，支持单条和批量嵌入。

设计要点：
- 无需 API Key，纯本地运行
- 兼容 LangChain Embeddings 接口（embed_query / embed_documents）
- 支持超时控制和错误处理
"""

import requests
import logging

logger = logging.getLogger(__name__)


class OllamaEmbeddingClient:
    """Ollama 嵌入模型客户端"""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen3-embedding:0.6b"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed_query(self, text: str) -> list[float]:
        """嵌入单个文本"""
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": text},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"][0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量嵌入文本"""
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"]
