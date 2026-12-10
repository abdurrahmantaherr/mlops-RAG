"""Locust load test for POST /query.

Env:
  LOCUST_QUERY_FILE   jsonl with {"question", "category"} (default evaluation/questions.jsonl)
  LOCUST_API_KEY      X-API-Key if the gateway requires one
  LOCUST_USE_CACHE    "true" lets the Redis answer cache serve repeats (default false: measure the real pipeline)
  LOCUST_THINK_MIN / LOCUST_THINK_MAX  seconds between requests per user (default 0 = closed-loop stress)

A "user" here is one closed-loop client: it sends a query, waits for the answer, then sends the next.
HTTP 429 (gateway backpressure) is counted as a failure so overload shows up in the error rate.
"""
import json
import os
import pathlib
import random

from locust import HttpUser, between, task

QFILE = os.getenv("LOCUST_QUERY_FILE", str(pathlib.Path(__file__).parent.parent / "evaluation" / "questions.jsonl"))
QUESTIONS = [json.loads(l)["question"] for l in open(QFILE) if l.strip()]
HEADERS = {"X-API-Key": os.environ["LOCUST_API_KEY"]} if os.getenv("LOCUST_API_KEY") else {}
USE_CACHE = os.getenv("LOCUST_USE_CACHE", "false").lower() == "true"
THINK = (float(os.getenv("LOCUST_THINK_MIN", "0")), float(os.getenv("LOCUST_THINK_MAX", "0")))


class RagUser(HttpUser):
    wait_time = between(*THINK)

    @task
    def ask(self):
        payload = {"query": random.choice(QUESTIONS), "use_cache": USE_CACHE}
        with self.client.post("/query", json=payload, headers=HEADERS, name="POST /query", catch_response=True) as r:
            if r.status_code == 200:
                r.success()
            elif r.status_code == 429:
                r.failure("429 backpressure")
            else:
                r.failure(f"HTTP {r.status_code}")
