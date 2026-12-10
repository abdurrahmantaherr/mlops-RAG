#!/usr/bin/env bash
# Fault-injection demo for assignment section 9. Run against a live stack:  scripts/chaos.sh <scenario>
# Scenarios: embedding | qdrant | llm | load | abstain | all.   Each prints PASS/FAIL based on observed behaviour.
set -uo pipefail
cd "$(dirname "$0")/.."
HOST=${HOST:-http://localhost:${GATEWAY_PORT:-8080}}
Q='{"query":"Does motor insurance cover damage caused by flooding?","use_cache":false}'
call() { curl -s -o /tmp/chaos_body -w '%{http_code}' -X POST "$HOST/query" -H 'content-type: application/json' ${API_KEY:+-H "X-API-Key: $API_KEY"} -d "${1:-$Q}"; }
pass() { echo "PASS: $*"; }; fail() { echo "FAIL: $*"; }

embedding() {
  echo "## Embedding replica fails -> requests keep succeeding on the remaining replicas"
  docker compose up -d --scale embedding=2 >/dev/null; sleep 5
  victim=$(docker compose ps -q embedding | head -1); docker kill "$victim" >/dev/null
  ok=0; for i in $(seq 1 20); do [[ $(call) == 200 ]] && ok=$((ok+1)); done
  [[ $ok -ge 19 ]] && pass "$ok/20 succeeded with one embedding replica killed" || fail "only $ok/20 succeeded"
  docker compose up -d --scale embedding=2 >/dev/null
}
qdrant() {
  echo "## Qdrant unavailable -> graceful 503 (single node; with replication the survivors keep serving)"
  docker compose stop qdrant >/dev/null; sleep 2
  code=$(call); [[ $code == 503 ]] && pass "503 retrieval_unavailable: $(cat /tmp/chaos_body)" || fail "got $code"
  docker compose start qdrant >/dev/null; sleep 5; [[ $(call) == 200 ]] && pass "recovered after restart" || fail "no recovery"
}
llm() {
  echo "## LLM API unavailable -> bounded retries, graceful error, then recovery (needs --profile mock + LLM_BASE_URL=http://mock-llm:8000/v1)"
  docker compose exec -T mock-llm python -c "import urllib.request,json;urllib.request.urlopen(urllib.request.Request('http://localhost:8000/admin/config',json.dumps({'fail_rate':1.0}).encode(),{'content-type':'application/json'}))"
  t0=$(date +%s.%N); code=$(call); t1=$(date +%s.%N)
  [[ $code == 503 ]] && pass "503 generation_unavailable in $(printf '%.1f' "$(echo "$t1-$t0" | bc)")s (bounded): $(head -c 160 /tmp/chaos_body)" || fail "got $code"
  docker compose exec -T mock-llm python -c "import urllib.request,json;urllib.request.urlopen(urllib.request.Request('http://localhost:8000/admin/config',json.dumps({'fail_rate':0.0}).encode(),{'content-type':'application/json'}))"
  [[ $(call) == 200 ]] && pass "recovered once the LLM came back" || fail "no recovery"
}
load() {
  echo "## High concurrent load -> load balancing / controlled backpressure (429) rather than collapse"
  locust -f loadtest/locustfile.py --headless --host "$HOST" -u 150 -r 50 -t 30s --only-summary 2>&1 | tail -15
  docker compose logs --since 1m gateway 2>/dev/null | grep -c backpressure_reject | xargs -I{} echo "backpressure rejections logged: {}"
}
abstain() {
  echo "## Relevant context unavailable -> abstain instead of hallucinating"
  for q in "What is the price of Bitcoin today?" "Does travel insurance cover damage to a spacecraft?"; do
    call "{\"query\":\"$q\",\"use_cache\":false}" >/dev/null
    python3 - <<PY
import json; b=json.load(open('/tmp/chaos_body'))
print(("PASS" if b.get("abstained") else "FAIL")+": abstained=%s reason=%s | $q" % (b.get("abstained"), b.get("abstain_reason")))
PY
  done
}
case "${1:-all}" in
  embedding) embedding;; qdrant) qdrant;; llm) llm;; load) load;; abstain) abstain;;
  all) abstain; embedding; qdrant; llm; load;;
  *) echo "usage: $0 embedding|qdrant|llm|load|abstain|all"; exit 2;;
esac
echo "(Invalid-document and duplicate-document scenarios belong to the offline pipeline's tests.)"
