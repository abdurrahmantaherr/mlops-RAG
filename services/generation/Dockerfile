FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
WORKDIR /app
COPY services/generation/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY common ./common
COPY services/generation/app.py ./app.py
RUN useradd -r -u 10001 appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
# One worker per container: scale horizontally with replicas, which also keeps Prometheus metrics per-process.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "30"]
