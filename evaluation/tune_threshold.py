"""Picks the abstention threshold (MIN_RETRIEVAL_SCORE) from a run_eval results.jsonl.
For each candidate threshold: share of answerable questions that still reach the LLM (recall) versus
share of unanswerable/irrelevant questions blocked before the LLM (specificity). Prints the table
and the threshold with the best balanced accuracy. Note: topically-close unanswerable questions
(e.g. the spacecraft one) cannot be separated by score alone; the LLM's INSUFFICIENT_CONTEXT rule covers those.
"""
import json
import sys

ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions"}
rows = [json.loads(l) for l in open(sys.argv[1])]
top = [(r["category"], max((c["score"] for c in r["retrieved"]), default=0.0)) for r in rows if r["status"] == 200]
pos = [s for c, s in top if c in ANSWERABLE]
neg = [s for c, s in top if c not in ANSWERABLE]
best = None
print("threshold  answerable_kept  negatives_blocked  balanced_acc")
for t in [x / 100 for x in range(20, 85, 5)]:
    rec = sum(s >= t for s in pos) / max(1, len(pos))
    spec = sum(s < t for s in neg) / max(1, len(neg))
    ba = (rec + spec) / 2
    print(f"{t:9.2f}  {rec:15.2f}  {spec:17.2f}  {ba:12.2f}")
    if best is None or ba > best[1]:
        best = (t, ba)
print(f"\nbest threshold: {best[0]:.2f} (balanced accuracy {best[1]:.2f})")
