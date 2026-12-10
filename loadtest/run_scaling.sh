#!/usr/bin/env bash
# Compare 1 / 2 / 4 replicas of every stateless tier under 1/10/25/50/100 concurrent users.
#
#   MODE=mock loadtest/run_scaling.sh    # infrastructure test against the simulated LLM
#   MODE=real loadtest/run_scaling.sh    # end-to-end with the real LLM (mind its rate limits!)
#
# Results land in loadtest/results/<MODE>/replicas_<N>/users_<U>_* and are plotted by plot_results.py.
# Report mock and real results SEPARATELY (assignment section 8).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${MODE:-mock}
DURATION=${DURATION:-60s}
REPLICAS=${REPLICAS:-"1 2 4"}
USERS=${USERS:-"1 10 25 50 100"}
HOST=${HOST:-http://localhost:${GATEWAY_PORT:-8080}}
PROFILE=""
if [[ "$MODE" == "mock" ]]; then
  PROFILE="--profile mock"
  export LLM_BASE_URL=http://mock-llm:8000/v1
  export LLM_MODEL=${LLM_MODEL:-mock-model}
fi
export CACHE_ENABLED=false           # measure the pipeline, not Redis
export MAX_INFLIGHT_QUERIES=${MAX_INFLIGHT_QUERIES:-256}
export LLM_MAX_CONCURRENCY=${LLM_MAX_CONCURRENCY:-64}

for n in $REPLICAS; do
  echo "=== $n replica(s) per tier ($MODE) ==="
  export GATEWAY_REPLICAS=$n EMBEDDING_REPLICAS=$n RETRIEVAL_REPLICAS=$n GENERATION_REPLICAS=$n
  docker compose $PROFILE up -d --build --remove-orphans
  for i in $(seq 1 60); do curl -sf "$HOST/ready" >/dev/null && break; sleep 2; done
  curl -sf "$HOST/ready" >/dev/null || { echo "stack not ready"; exit 1; }
  for _ in 1 2 3; do curl -s -X POST "$HOST/query" -H 'content-type: application/json' \
      -d '{"query":"warm up: what does motor insurance cover?","use_cache":false}' >/dev/null || true; done

  for u in $USERS; do
    out="loadtest/results/$MODE/replicas_$n"; mkdir -p "$out"
    echo "--- $u users"
    ( while true; do
        docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' | sed "s/^/$(date +%s),/" >> "$out/users_${u}_docker_stats.csv"
        sleep 2
      done ) &
    sampler=$!
    locust -f loadtest/locustfile.py --headless --host "$HOST" -u "$u" -r "$(( u < 10 ? u : 10 ))" -t "$DURATION" \
      --csv "$out/users_$u" --only-summary || true
    kill $sampler 2>/dev/null || true; wait $sampler 2>/dev/null || true
    sleep 5
  done
done
python3 loadtest/plot_results.py --mode "$MODE"
