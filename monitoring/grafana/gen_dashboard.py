"""Generates dashboards/rag-online.json. Run: python monitoring/grafana/gen_dashboard.py"""
import json
import pathlib

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
panels = []
_id = [0]
CMP = 'container_label_com_docker_compose_service'


def panel(title, targets, x, y, w=8, h=8, kind="timeseries", unit=None, ds=PROM, desc=None, extra=None):
    _id[0] += 1
    p = {
        "id": _id[0], "title": title, "type": kind, "datasource": ds,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": chr(65 + i), "datasource": ds, "expr": t[0], "legendFormat": t[1]} for i, t in enumerate(targets)],
        "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []},
    }
    if desc:
        p["description"] = desc
    if extra:
        p.update(extra)
    panels.append(p)


def q(quantile, metric, by="", window="1m"):
    return f"histogram_quantile({quantile}, sum by (le{by}) (rate({metric}_bucket[{window}])))"


row = 0
panel("Throughput (queries/s)", [('sum by (outcome) (rate(rag_queries_total[1m]))', "{{outcome}}")], 0, row, unit="reqps")
panel("End-to-end latency p50 / p95 / p99", [(q(0.5, "rag_query_duration_seconds"), "p50"), (q(0.95, "rag_query_duration_seconds"), "p95"),
                                              (q(0.99, "rag_query_duration_seconds"), "p99")], 8, row, unit="s")
panel("Error rate", [('sum(rate(rag_queries_total{outcome="error"}[1m])) / clamp_min(sum(rate(rag_queries_total[1m])), 0.001)', "errors")],
      16, row, unit="percentunit")
row += 8
panel("Stage latency p95 (embedding / vector search / retrieval / generation)",
      [(q(0.95, "rag_stage_duration_seconds", ", stage"), "{{stage}}")], 0, row, unit="s")
panel("LLM API latency p50 / p95", [(q(0.5, "llm_request_duration_seconds"), "p50"), (q(0.95, "llm_request_duration_seconds"), "p95")], 8, row, unit="s")
panel("Abstentions per second by reason", [("sum by (reason) (rate(rag_abstentions_total[1m]))", "{{reason}}")], 16, row, unit="reqps")
row += 8
panel("LLM tokens / s (input vs output)", [("sum by (type) (rate(llm_tokens_total[1m]))", "{{type}}")], 0, row)
panel("Estimated LLM cost (USD, cumulative)", [("sum(llm_cost_usd_total)", "total USD")], 8, row, unit="currencyUSD", kind="stat",
      extra={"options": {"reduceOptions": {"calcs": ["lastNotNull"]}}})
panel("LLM retries and rate limits / s", [("sum by (reason) (rate(llm_retries_total[1m]))", "retry: {{reason}}"),
                                         ("rate(llm_rate_limited_total[1m])", "HTTP 429")], 16, row)
row += 8
panel("Healthy replicas per tier", [("count by (job) (up == 1)", "{{job}}")], 0, row, kind="stat",
      desc="One scrape target per replica; scale with `docker compose up -d --scale <svc>=N`.")
panel("In-flight queries per gateway replica", [("rag_inflight_queries", "{{instance}}")], 8, row)
panel("Cache hit ratio (Redis)", [('sum by (cache) (rate(cache_requests_total{result="hit"}[1m])) / clamp_min(sum by (cache) (rate(cache_requests_total{result=~"hit|miss"}[1m])), 0.001)', "{{cache}}")],
      16, row, unit="percentunit")
row += 8
panel("CPU per service (cores)", [(f'sum by ({CMP}) (rate(container_cpu_usage_seconds_total{{{CMP}=~"gateway|retrieval|embedding|generation|qdrant|redis"}}[1m]))', "{{" + CMP + "}}")], 0, row)
panel("Memory per service", [(f'sum by ({CMP}) (container_memory_working_set_bytes{{{CMP}=~"gateway|retrieval|embedding|generation|qdrant|redis"}})', "{{" + CMP + "}}")], 8, row, unit="bytes")
panel("Downstream calls and retries / s", [("sum by (target, outcome) (rate(downstream_requests_total[1m]))", "{{target}} {{outcome}}"),
                                           ("sum by (target) (rate(downstream_retries_total[1m]))", "retry {{target}}")], 16, row)
row += 8
panel("Qdrant vectors (points) in collection", [("max by (collection) (qdrant_collection_points)", "{{collection}}")], 0, row, kind="stat")
panel("Qdrant search latency p50 / p95", [(q(0.5, "qdrant_search_duration_seconds"), "p50"), (q(0.95, "qdrant_search_duration_seconds"), "p95")], 8, row, unit="s")
panel("Top retrieval score distribution (p50)", [(q(0.5, "retrieval_top_score"), "p50 top score")], 16, row,
      desc="Use to tune MIN_RETRIEVAL_SCORE (abstention threshold).")
row += 8
panel("Ingestion throughput (chunks indexed / s)", [("sum(rate(ingestion_chunks_indexed_total[1m]))", "chunks/s"),
                                                   ("sum(rate(ingestion_documents_processed_total[1m]))", "docs/s")], 0, row,
      desc="Emitted by the offline pipeline; see docs/INTERFACE_CONTRACT.md for metric names.")
panel("Active alerts", [('ALERTS{alertstate="firing"}', "{{alertname}} {{instance}}")], 8, row, kind="table")
panel("HTTP 5xx by service", [('sum by (service) (rate(http_requests_total{status=~"5.."}[1m]))', "{{service}}")], 16, row, unit="reqps")
row += 8
panel("Logs (gateway, retrieval, embedding, generation)", [('{service=~"gateway|retrieval|embedding|generation|lb"} | json', "")], 0, row, w=24, h=10,
      kind="logs", ds=LOKI, desc='Filter one request end-to-end: {service=~".+"} | json | request_id="<id>"',
      extra={"options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending"}})
row += 10
panel("Error logs", [('{service=~".+", level=~"ERROR|WARNING"} | json', "")], 0, row, w=24, h=8, kind="logs", ds=LOKI)

dashboard = {
    "uid": "rag-online", "title": "RAG Online Pipeline", "tags": ["rag", "mlops"], "timezone": "browser",
    "schemaVersion": 39, "version": 1, "refresh": "5s", "time": {"from": "now-15m", "to": "now"},
    "panels": panels,
}
out = pathlib.Path(__file__).parent / "dashboards" / "rag-online.json"
out.write_text(json.dumps(dashboard, indent=2))
print("wrote", out, len(panels), "panels")
