# =============================================================
# exception-agent-python - Docker 镜像构建
# =============================================================
# 采用多阶段构建（multi-stage build）策略：
#   Stage 1 (builder)：编译安装 Python 依赖到独立前缀目录
#   Stage 2 (runtime)：仅复制编译产物和应用代码，减小最终镜像体积
#
# 安全实践：
#   - 使用非 root 用户（appuser）运行应用，降低容器逃逸风险
#   - 内置 HEALTHCHECK 指令，配合 Docker/K8s 健康探针使用
# =============================================================

# ----- Stage 1: 构建阶段 -----
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
# --prefix=/install 将依赖安装到独立目录，便于复制到运行时镜像
# --no-cache-dir 避免 pip 缓存占用构建层空间
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ----- Stage 2: 运行时阶段 -----
FROM python:3.11-slim
WORKDIR /app

# 从构建阶段复制已安装的 Python 依赖
COPY --from=builder /install /usr/local

# 复制应用源代码
COPY . .

# 安装 curl 供 HEALTHCHECK 使用
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# 创建非 root 用户并设置文件权限
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

# 暴露应用端口
EXPOSE 8080

# 健康检查：每 30 秒探测一次，超时 5 秒视为失败
HEALTHCHECK --interval=30s --timeout=5s \
    CMD curl -f http://localhost:8080/health || exit 1

# 启动命令：使用 uvicorn 运行 FastAPI 应用
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
