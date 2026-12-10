FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
WORKDIR /app
COPY services/embedding/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV FASTEMBED_CACHE_PATH=/opt/fastembed
# Bake the model into the image so replicas start fast and need no internet at runtime.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='${EMBEDDING_MODEL}')"
RUN chmod -R a+rwX /opt/fastembed
ENV HF_HUB_OFFLINE=1
COPY common ./common
COPY services/embedding/app.py ./app.py
RUN useradd -r -u 10001 appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
# One worker per container: scale horizontally with replicas, which also keeps Prometheus metrics per-process.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "30"]
