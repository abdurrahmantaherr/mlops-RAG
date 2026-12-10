FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir httpx==0.29.0 qdrant-client==1.20.0
COPY scripts/seed_sample.py .
CMD ["python", "seed_sample.py"]
