
from locust import HttpUser, task, between


class RAGUser(HttpUser):
    # Wait 1–3 seconds between requests
    wait_time = between(1, 3)

    @task
    def ask_question(self):
        self.client.post(
            "/ask",
            json={
                "question": "What is the insurance coverage provided?"
            },
            name="/ask"
        )
