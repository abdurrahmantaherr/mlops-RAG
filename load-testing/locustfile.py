"""
Locust load test for the RAGOps API Gateway.

Endpoint under test (inspected from services/gateway/app.py):
    POST /ask   body: {"question": str, "top_k": int (1-20, default 5)}
    200 response: {"answer": str, "abstained": bool, "sources": [...], ...}

A request counts as a SUCCESS only if it returns HTTP 200 *and* a non-empty
answer. Abstentions on in-domain questions are valid answers (the system is
designed to abstain); HTTP errors / empty answers / timeouts are FAILURES.

Run (from the project root, PowerShell):
    python -m locust -f load-testing\\locustfile.py --host http://localhost:8000
    # headless example:
    python -m locust -f load-testing\\locustfile.py --host http://localhost:8000 `
        --headless -u 10 -r 5 -t 60s --csv load-testing\\results\\example

The full replica x users matrix is automated by load-testing\\run_matrix.py.
"""

import os
import random

from locust import HttpUser, task, between, constant_pacing, events

# Sample evaluation queries from the assignment (section 4.1) + a few extra
# realistic insurance questions.
QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "Does travel insurance cover damage to a spacecraft?",
    "What is the price of Bitcoin today?",
    "Is loss of baggage covered under the domestic air travel policy?",
    "What is the excess or deductible under the motor policy?",
    "Are earthquakes covered under the home insurance policy?",
    "Who is eligible for international travel insurance cover?",
    "How soon must a claim be notified to the insurer?",
]

TOP_K = int(os.getenv("LOCUST_TOP_K", "5"))
# Optional: one request every N seconds per user (used for the real-LLM run so
# we stay near Groq's free-tier limits). Default: 1-3 s think time.
PACING = os.getenv("LOCUST_PACING", "")
REQUEST_TIMEOUT = float(os.getenv("LOCUST_TIMEOUT", "120"))

# Count which replica served each request (from the load balancer header)
served_by = {}


class RAGUser(HttpUser):
    # Think time between questions, like a real user reading the answer
    wait_time = constant_pacing(float(PACING)) if PACING else between(1, 3)

    @task
    def ask_question(self):
        question = random.choice(QUESTIONS)
        with self.client.post(
            "/ask",
            json={"question": question, "top_k": TOP_K},
            name="/ask",
            timeout=REQUEST_TIMEOUT,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:120]}")
                return
            try:
                body = response.json()
            except ValueError:
                response.failure("Response is not valid JSON")
                return
            answer = (body.get("answer") or "").strip()
            if not answer:
                response.failure("Empty answer")
                return
            if not body.get("abstained") and not body.get("sources"):
                response.failure("Answer without any source references")
                return
            replica = response.headers.get("X-Served-By", "unknown")
            served_by[replica] = served_by.get(replica, 0) + 1
            response.success()


@events.quitting.add_listener
def report_replicas(environment, **_):
    if served_by:
        print("Gateway replicas that served requests:", dict(sorted(served_by.items())))
