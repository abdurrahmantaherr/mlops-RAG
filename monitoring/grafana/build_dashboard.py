import json, sys

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
panels = []
pid = [0]
SVC = 'gateway|ingestion|embedding|retrieval|generation'


def nid():
    pid[0] += 1
    return pid[0]


def row(title, y):
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})


def ts(title, targets, x, y, w=12, h=8, unit="short", desc="", stack=False):
    panels.append({
        "type": "timeseries", "title": title, "id": nid(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "fieldConfig": {"defaults": {"unit": unit, "custom": {
            "lineWidth": 2, "fillOpacity": 10, "showPoints": "never", "spanNulls": True,
            "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["lastNotNull", "max"]},
                    "tooltip": {"mode": "multi"}},
        "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": l, "datasource": PROM}
                    for i, (e, l) in enumerate(targets)],
    })


def stat(title, expr, x, y, w=4, h=4, unit="short", decimals=None, thresholds=None, desc="", instant=True):
    fc = {"defaults": {"unit": unit, "color": {"mode": "thresholds"},
                       "thresholds": {"mode": "absolute", "steps": thresholds or [{"color": "green", "value": None}]}},
          "overrides": []}
    if decimals is not None:
        fc["defaults"]["decimals"] = decimals
    panels.append({
        "type": "stat", "title": title, "id": nid(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": y}, "fieldConfig": fc,
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "value", "graphMode": "area", "textMode": "auto"},
        "targets": [{"refId": "A", "expr": expr, "datasource": PROM, "instant": instant}],
    })


y = 0
row("Overview", y); y += 1
stat("Query throughput (req/s)", 'sum(rate(ragops_http_requests_total{service="gateway",endpoint="/ask"}[1m]))', 0, y, unit="reqps", decimals=2)
stat("P95 end-to-end latency", 'histogram_quantile(0.95, sum by (le) (rate(ragops_query_duration_seconds_bucket[5m])))', 4, y, unit="s", decimals=2,
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 5}, {"color": "red", "value": 10}])
stat("Error rate (/ask, 5m)", 'sum(rate(ragops_http_requests_total{service="gateway",endpoint="/ask",status=~"5.."}[5m])) / clamp_min(sum(rate(ragops_http_requests_total{service="gateway",endpoint="/ask"}[5m])), 1e-9) or vector(0)', 8, y, unit="percentunit", decimals=2,
     thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.01}, {"color": "red", "value": 0.05}])
stat("Healthy targets", f'sum(up{{job=~"{SVC}|qdrant"}})', 12, y, decimals=0)
stat("Unhealthy targets", f'count(up{{job=~"{SVC}|qdrant"}} == 0) or vector(0)', 16, y, decimals=0,
     thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}])
stat("Vectors in Qdrant", 'sum(collection_points{id="insurance_documents"}) / 2', 20, y, decimals=0,
     desc="Unique vectors = points stored on all nodes / replication factor (2)")
y += 4

panels.append({
    "type": "table", "title": "Service health (up = 1) per replica", "id": nid(), "datasource": PROM,
    "gridPos": {"h": 7, "w": 24, "x": 0, "y": y},
    "targets": [{"refId": "A", "expr": f'up{{job=~"{SVC}|qdrant"}}', "format": "table", "instant": True, "datasource": PROM}],
    "transformations": [{"id": "organize", "options": {"excludeByName": {"Time": True, "__name__": True}, "renameByName": {"Value": "up"}}}],
    # colour only the "up" column: text columns would always get the base (red) colour
    "fieldConfig": {"defaults": {"thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]}},
                    "overrides": [{"matcher": {"id": "byName", "options": "up"},
                                   "properties": [{"id": "custom.cellOptions", "value": {"type": "color-background"}}]}]},
    "options": {"showHeader": True},
})
y += 7

row("Throughput & latency", y); y += 1
ts("Request throughput by service (req/s)",
   [('sum by (service) (rate(ragops_http_requests_total{endpoint!~"/health|/metrics"}[1m]))', "{{service}}")], 0, y, unit="reqps")
ts("Gateway throughput per replica (req/s)",
   [('sum by (instance) (rate(ragops_http_requests_total{service="gateway",endpoint="/ask"}[1m]))', "{{instance}}")], 12, y, unit="reqps",
   desc="Each line is one gateway replica: proves the load balancer spreads traffic")
y += 8
ts("End-to-end latency P50 / P95 / P99",
   [(f'histogram_quantile({q}, sum by (le) (rate(ragops_query_duration_seconds_bucket[1m])))', f"P{int(q*100)}") for q in (0.5, 0.95, 0.99)],
   0, y, unit="s")
ts("Stage latency P95 (embedding / Qdrant / LLM)",
   [('histogram_quantile(0.95, sum by (le) (rate(ragops_retrieval_query_embedding_duration_seconds_bucket[1m])))', "query embedding"),
    ('histogram_quantile(0.95, sum by (le) (rate(ragops_qdrant_search_duration_seconds_bucket[1m])))', "qdrant search"),
    ('histogram_quantile(0.95, sum by (le) (rate(ragops_stage_duration_seconds_bucket{stage="retrieval"}[1m])))', "retrieval (total)"),
    ('histogram_quantile(0.95, sum by (le, mode) (rate(ragops_llm_duration_seconds_bucket[1m])))', "LLM ({{mode}})")],
   12, y, unit="s")
y += 8
ts("Error rate by service (5xx share)",
   [('sum by (service) (rate(ragops_http_requests_total{status=~"5..",endpoint!~"/health|/metrics"}[1m])) / clamp_min(sum by (service) (rate(ragops_http_requests_total{endpoint!~"/health|/metrics"}[1m])), 1e-9) or (sum by (service) (rate(ragops_http_requests_total{endpoint!~"/health|/metrics"}[1m])) * 0)', "{{service}}")],
   0, y, unit="percentunit")
ts("Query outcomes (req/s)",
   [('sum by (outcome) (rate(ragops_queries_total[1m]))', "{{outcome}}")], 12, y, unit="reqps", stack=True)
y += 8

row("Resources (per replica)", y); y += 1
ts("CPU usage (cores)",
   [(f'sum by (job, instance) (rate(process_cpu_seconds_total{{job=~"{SVC}"}}[1m]))', "{{job}} {{instance}}"),
    ('sum by (instance) (cpu_cores_used)', "qdrant {{instance}}")], 0, y, unit="short")
ts("Memory (resident)",
   [(f'process_resident_memory_bytes{{job=~"{SVC}"}}', "{{job}} {{instance}}"),
    ('memory_resident_bytes{job="qdrant"}', "qdrant {{instance}}")], 12, y, unit="bytes")
y += 8

row("LLM, retrieval & ingestion", y); y += 1
ts("Token consumption (tokens/min)",
   [('sum by (type, mode) (rate(ragops_llm_tokens_total[5m])) * 60', "{{type}} ({{mode}})")], 0, y, w=8, unit="short")
stat("Estimated LLM cost (USD, total)", 'sum(ragops_llm_cost_usd_total{mode="groq"}) or vector(0)', 8, y, w=4, h=8, unit="currencyUSD", decimals=4)
ts("LLM errors & retries",
   [('sum by (reason) (increase(ragops_llm_errors_total[5m])) or vector(0)', "error: {{reason}}"),
    ('sum(increase(ragops_llm_retries_total[5m])) or vector(0)', "retries"),
    ('sum by (reason) (increase(ragops_abstentions_total[5m]))', "abstained: {{reason}}")], 12, y, unit="short")
y += 8
ts("Retrieval statistics",
   [('histogram_quantile(0.5, sum by (le) (rate(ragops_retrieval_top_score_bucket[5m])))', "median top-1 similarity"),
    ('sum(rate(ragops_retrieved_chunks_sum[5m])) / clamp_min(sum(rate(ragops_retrieved_chunks_count[5m])), 1e-9)', "avg chunks / query")], 0, y, unit="short")
ts("Ingestion throughput",
   [('sum(rate(ragops_ingestion_chunks_indexed_total[5m]))', "chunks indexed / s"),
    ('sum(rate(ragops_vectors_stored_total[5m]))', "vectors stored / s (embedding)"),
    ('sum by (status) (increase(ragops_ingestion_documents_total[1h]))', "documents {{status}} (1h)")], 12, y, unit="short")
y += 8

row("Qdrant", y); y += 1
ts("Points per node / collection",
   [('collection_points', "{{instance}} {{id}}")], 0, y, w=6, unit="short")
ts("Qdrant REST latency (avg)",
   [('sum by (instance) (rate(rest_responses_duration_seconds_sum[1m])) / clamp_min(sum by (instance) (rate(rest_responses_duration_seconds_count[1m])), 1e-9)', "{{instance}}")],
   6, y, w=6, unit="s")
ts("Qdrant storage used (disk)",
   [('ragops_qdrant_storage_bytes', "{{node}} total"),
    ('sum(ragops_qdrant_collection_storage_bytes{collection="insurance_documents"})', "insurance_documents (all replicas)")],
   12, y, w=6, unit="bytes", desc="Disk space used by each node's volume, measured by qdrant-storage-exporter")
ts("Qdrant replica health",
   [('sum(collection_active_replicas_min)', "min active replicas"), ('sum(collection_dead_replicas)', "dead replicas")], 18, y, w=6, unit="short")
y += 8

row("Logs (Loki)", y); y += 1
panels.append({
    "type": "logs", "title": "Errors & warnings (all services)", "id": nid(), "datasource": LOKI,
    "gridPos": {"h": 9, "w": 24, "x": 0, "y": y},
    "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": True},
    "targets": [{"refId": "A", "datasource": LOKI, "expr": '{service=~"gateway|ingestion|embedding|retrieval|generation", level=~"error|warning"}'}],
})
y += 9
panels.append({
    "type": "logs", "title": "Processed queries (gateway)", "id": nid(), "datasource": LOKI,
    "gridPos": {"h": 9, "w": 24, "x": 0, "y": y},
    "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": True},
    "targets": [{"refId": "A", "datasource": LOKI, "expr": '{service="gateway"} |= "query processed" | json'}],
})

dash = {
    "uid": "ragops-overview", "title": "RAGOps Overview", "tags": ["ragops"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
    "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
    "panels": panels, "templating": {"list": []}, "annotations": {"list": []},
}
json.dump(dash, open(sys.argv[1], "w"), indent=2)
print(len(panels), "panels")
