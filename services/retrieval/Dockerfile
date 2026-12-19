FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8003

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health', timeout=4)"

# One process per container: scale with replicas (docker compose --scale),
# which also keeps Prometheus metrics correct (one registry per container).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003", "--no-access-log", "--timeout-keep-alive", "65"]
