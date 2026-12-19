# Load-testing toolbox: Locust + plotting libs.
# Runs inside the compose network, so Windows security policies (App Control
# blocking compiled Python extensions) do not affect it.
FROM python:3.11-slim

RUN pip install --no-cache-dir locust==2.48.0 matplotlib==3.9.2

WORKDIR /mnt/load-testing
ENTRYPOINT ["locust"]
