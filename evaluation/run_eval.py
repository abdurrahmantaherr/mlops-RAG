"""
Automated RAG evaluation (Ragas-equivalent, no LLM judge).

Why not Ragas itself? Ragas needs an LLM judge for most metrics (several extra
LLM calls per question). The Groq free tier allows ~100 requests/day per model,
which is not enough to judge 50 questions x several configurations. Instead we
compute deterministic, reproducible equivalents using the SAME open-source
embedding model the system uses (via the Embedding service):

  answer_relevancy   cosine(embed(question), embed(answer))                (answerable Qs, non-abstained)
  faithfulness       share of answer sentences supported by the retrieved context:
                     >=70% of stemmed content words present, or cosine >=0.60 with a context sentence
  context_precision  rank-aware precision of retrieved chunks; a chunk is relevant if
                     its (document, page) is one of the reference sources (= Ragas AP formula)
  context_recall     share of reference (document, page) sources that were retrieved
  answer_correctness 0.5 * token-F1(answer, reference) + 0.5 * cosine(answer, reference)
  abstention         unanswerable / irrelevant Qs must abstain; answerable Qs should not
  latency            end-to-end time measured by the gateway + client wall time

Usage (PowerShell, project root):
  # retrieval-only experiment (no LLM calls): chunk size / overlap / top-k
  python evaluation\\run_eval.py retrieval --collections insurance_documents exp_c512_o10 --top-k 3 5 10
  # end-to-end evaluation through the gateway
  python evaluation\\run_eval.py e2e --name A_gptoss120b_k5 --model openai/gpt-oss-120b --top-k 5
  # re-score saved answers after the reference dataset changed (no LLM calls)
  python evaluation\\run_eval.py rescore
Results go to evaluation/results/.
"""

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATASET = ROOT / "eval_dataset.json"
GATEWAY = "http://localhost:8000"
RETRIEVAL = "http://localhost:8003"
EMBEDDING = "http://localhost:8002"

STOP = set("""a an the and or of to in on for by with at from as is are was were be been being this that these
those it its if not no any all such shall will may can under than then there their which who whom whose what when
where how does do did i you your we our they them he his she her has have had per each every other into over
also only up out about more most so but""".split())
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions"}


# ---------------------------------------------------------------- helpers
def post(url, payload, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


_emb_cache = {}


def embed(texts):
    todo = [t for t in texts if t not in _emb_cache]
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]
        for t, v in zip(batch, post(f"{EMBEDDING}/embed", {"texts": batch})["vectors"]):
            _emb_cache[t] = v
    return [_emb_cache[t] for t in texts]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9][a-z0-9,.\-/]*[a-z0-9]|[a-z0-9]", text.lower().replace(",", ""))
            if t not in STOP and len(t) > 1]


def stem(t):
    """Very light suffix stripping so 'covers'/'covered'/'covering' compare equal."""
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def stems(text):
    return [stem(t) for t in tokens(text)]


def strip_citations(text):
    return re.sub(r"\[\s*Source[\s  ]*\d+\s*\]", "", text)


def split_sentences(text, min_tokens=3):
    return [s.strip() for s in re.split(r"(?<=[.!?;:])\s+|\n+", text) if len(tokens(s)) >= min_tokens]


def token_f1(pred, ref):
    p, r = stems(pred), stems(ref)
    if not p or not r:
        return 0.0
    common = {}
    for t in p:
        common[t] = min(p.count(t), r.count(t))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(r)
    return 2 * prec * rec / (prec + rec)


def faithfulness(answer, contexts, lexical_min=0.7, semantic_min=0.6):
    """Share of answer sentences supported by the retrieved context.

    A sentence is supported if >= 70 % of its (stemmed) content words occur in the context
    (lexical support) OR its embedding has cosine >= 0.60 with some context sentence
    (paraphrase support; calibrated: supported paraphrases 0.67-0.73, unsupported 0.19).
    Mirrors Ragas' "claims supported by context" without an LLM judge. Limitation: embeddings
    do not detect negation, so a contradicting sentence can still count as supported.
    """
    sentences = split_sentences(strip_citations(answer))
    if not sentences:
        return None
    ctx_text = " ".join(contexts)
    ctx_stems = set(stems(ctx_text))
    ctx_sents = split_sentences(ctx_text)
    ctx_vecs = embed(ctx_sents) if ctx_sents else []
    supported = 0
    for s, sv in zip(sentences, embed(sentences)):
        toks = stems(s)
        lexical = sum(t in ctx_stems for t in toks) / len(toks)
        semantic = max((cosine(sv, v) for v in ctx_vecs), default=0.0)
        if lexical >= lexical_min or semantic >= semantic_min:
            supported += 1
    return supported / len(sentences)


def context_scores(retrieved, sources, data):
    """Ragas-style context precision (average precision) and recall over (doc, page) sources.

    Pages listed in the dataset's "duplicate_pages" (a second scan of the same form) count as the
    original page, so retrieving the identical text from the duplicate is not scored as a miss.
    """
    doc_names = data["documents"]
    same = {(doc_names[d], int(dup)): orig for d, m in data.get("duplicate_pages", {}).items() for dup, orig in m.items()}

    def page_of(c):
        key = (c["document_name"], c["page_number"])
        return (key[0], same.get(key, key[1]))

    ref = {(doc_names[s["doc"]], s["page"]) for s in sources}
    rel = [page_of(c) in ref for c in retrieved]
    if not ref:
        return None, None
    hits, ap = 0, 0.0
    for k, r in enumerate(rel, start=1):
        if r:
            hits += 1
            ap += hits / k
    precision = ap / hits if hits else 0.0
    found = {page_of(c) for c in retrieved} & ref
    recall = len(found) / len(ref)
    return precision, recall


def is_abstention(answer):
    return bool(re.search(r"(don't|do not) have enough information", answer or "", re.I))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def pctl(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(xs[min(len(xs) - 1, int(math.ceil(q * len(xs))) - 1)], 3)


# ---------------------------------------------------------------- retrieval experiment
def run_retrieval(args, data):
    qs = [q for q in data["questions"] if q["category"] in ANSWERABLE]
    rows = []
    for coll in args.collections:
        for k in args.top_k:
            prec, rec, lat, top1, ctx_words = [], [], [], [], []
            for q in qs:
                t0 = time.perf_counter()
                r = post(f"{RETRIEVAL}/search", {"question": q["question"], "top_k": k, "collection": coll,
                                                 "route_documents": args.routing == "on"})
                lat.append(time.perf_counter() - t0)
                p, rc = context_scores(r["results"], q["sources"], data)
                prec.append(p)
                rec.append(rc)
                top1.append(r["results"][0]["score"] if r["results"] else None)
                ctx_words.append(sum(len(c["text"].split()) for c in r["results"]))
            row = {"collection": coll, "routing": args.routing, "top_k": k, "questions": len(qs),
                   "context_precision": mean(prec), "context_recall": mean(rec),
                   "mean_top1_score": mean(top1), "avg_latency_ms": round(1000 * statistics.mean(lat), 1),
                   "p95_latency_ms": round(1000 * pctl(lat, 0.95), 1),
                   "avg_context_words": round(statistics.mean(ctx_words))}
            rows.append(row)
            print(row)
    out = RESULTS / f"{args.name or 'retrieval_experiment'}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}")


# ---------------------------------------------------------------- end-to-end evaluation
def ask(q, args):
    payload = {"question": q["question"], "top_k": args.top_k}
    if args.model:
        payload["model"] = args.model
    if args.collection:
        payload["collection"] = args.collection
    for attempt in range(args.max_attempts):
        t0 = time.perf_counter()
        try:
            body = post(f"{GATEWAY}/ask", payload)
            body["_wall"] = time.perf_counter() - t0
            return body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:200]
            if exc.code in (429, 503) and attempt + 1 < args.max_attempts:
                print(f"  {q['id']}: HTTP {exc.code} (rate limit / unavailable), waiting {args.backoff}s")
                time.sleep(args.backoff)
                continue
            return {"_error": f"HTTP {exc.code}: {detail}", "_wall": time.perf_counter() - t0}
    return {"_error": "gave up", "_wall": 0}


def evaluate_one(q, body, data):
    answer = body.get("answer", "")
    abstained = bool(body.get("abstained")) or is_abstention(answer)
    answerable = q["category"] in ANSWERABLE
    row = {"id": q["id"], "category": q["category"], "question": q["question"],
           "answer": answer, "abstained": abstained, "error": body.get("_error"),
           "latency_s": (body.get("timings") or {}).get("total_seconds"), "wall_s": round(body.get("_wall", 0), 3),
           "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"),
           "completion_tokens": (body.get("usage") or {}).get("completion_tokens"),
           "cost_usd": (body.get("usage") or {}).get("cost_usd"),
           "retrieved_sources": [f"{s['document_name']}#p{s['page_number']}" for s in body.get("sources", [])]}
    if body.get("_error"):
        return row
    row["abstention_correct"] = abstained if not answerable else not abstained
    if answerable:
        # Retrieved context is re-fetched (same retrieval call the gateway made)
        ctx = body.get("_contexts", [])
        p, r = context_scores(ctx, q["sources"], data)
        row["context_precision"], row["context_recall"] = p, r
        if not abstained:
            clean = strip_citations(answer)
            qv, av, rv = embed([q["question"], clean, q["reference_answer"]])
            row["answer_relevancy"] = round(cosine(qv, av), 4)
            row["faithfulness"] = faithfulness(answer, [c["text"] for c in ctx])
            row["answer_correctness"] = round(0.5 * token_f1(clean, q["reference_answer"]) + 0.5 * cosine(av, rv), 4)
        else:
            row["answer_relevancy"] = row["faithfulness"] = None
            row["answer_correctness"] = 0.0
    return row


def summarise(results, name, model, top_k, collection, wall_clock_s, run_at):
    ok = [r for r in results if not r["error"]]
    ans = [r for r in ok if r["category"] in ANSWERABLE]
    neg = [r for r in ok if r["category"] not in ANSWERABLE]
    lat = [r["latency_s"] for r in ok if r["latency_s"] is not None]
    summary = {
        "config": name, "model": model, "top_k": top_k,
        "collection": collection,
        "questions": len(results), "errors": len(results) - len(ok),
        "faithfulness": mean(r.get("faithfulness") for r in ans),
        "answer_relevancy": mean(r.get("answer_relevancy") for r in ans),
        "context_precision": mean(r.get("context_precision") for r in ans),
        "context_recall": mean(r.get("context_recall") for r in ans),
        "answer_correctness": mean(r.get("answer_correctness") for r in ans),
        "false_abstention_rate": mean(float(r["abstained"]) for r in ans),
        "unanswerable_abstention_acc": mean(float(r["abstained"]) for r in neg if r["category"] == "unanswerable"),
        "irrelevant_abstention_acc": mean(float(r["abstained"]) for r in neg if r["category"] == "irrelevant"),
        "avg_latency_s": mean(lat), "p50_latency_s": pctl(lat, 0.5), "p95_latency_s": pctl(lat, 0.95),
        "total_prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in ok),
        "total_completion_tokens": sum(r.get("completion_tokens") or 0 for r in ok),
        "total_cost_usd": round(sum(r.get("cost_usd") or 0 for r in ok), 6),
        "wall_clock_s": wall_clock_s,
        "run_at": run_at,
    }
    by_cat = {}
    for cat in ["simple_factual", "complex_conditional", "cross_document", "exclusions"]:
        rs = [r for r in ans if r["category"] == cat]
        by_cat[cat] = {"answer_correctness": mean(r.get("answer_correctness") for r in rs),
                       "faithfulness": mean(r.get("faithfulness") for r in rs),
                       "context_recall": mean(r.get("context_recall") for r in rs)}
    summary["by_category"] = by_cat
    return summary


def save_e2e(results, summary):
    """Write per-question answers, the JSON summary and this config's row of e2e_summary.csv."""
    name = summary["config"]
    with open(RESULTS / f"{name}_answers.jsonl", "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(RESULTS / f"{name}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    flat = RESULTS / "e2e_summary.csv"
    rows = []
    if flat.exists():
        with open(flat, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["config"] != name]
    keys = [k for k in summary if k != "by_category"]
    rows.append({k: summary[k] for k in keys})
    keys = list(dict.fromkeys(k for r in rows for k in r))  # runs may have different optional columns
    with open(flat, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["config"]))


def run_e2e(args, data):
    qs = data["questions"]
    if args.ids:
        qs = [q for q in qs if q["id"] in args.ids]
    if args.limit:
        qs = qs[:args.limit]
    results = []
    routed = []  # documents chosen by policy routing, per question

    def work(q):
        # context used for precision/recall: same query against retrieval
        found = post(f"{RETRIEVAL}/search", {"question": q["question"], "top_k": args.top_k,
                                             "collection": args.collection})
        ctx = found["results"]
        routed.append(found.get("routed_documents"))
        body = ask(q, args)
        body["_contexts"] = ctx
        row = evaluate_one(q, body, data)
        print(f"  {q['id']} {q['category'][:12]:12s} abst={row['abstained']!s:5s} "
              f"err={row['error'] or '-'} lat={row['latency_s']}")
        if args.pacing:
            time.sleep(args.pacing)
        return row

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(work, qs))
    wall = time.perf_counter() - t0

    if args.ids:  # spot check of selected questions: keep the answers, no configuration-level scores
        with open(RESULTS / f"{args.name}_answers.jsonl", "w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return

    summary = summarise(results, args.name, args.model or "default", args.top_k,
                        args.collection or "insurance_documents", round(wall, 1),
                        time.strftime("%Y-%m-%dT%H:%M:%S"))
    summary["routing"] = "on" if any(routed) else "off"
    print(json.dumps(summary, indent=2))
    save_e2e(results, summary)


def run_rescore(args, data):
    """Re-score saved answers against the current references. No LLM calls.

    Answers, abstentions, latency, tokens and cost are kept from the original run; only the metrics
    that depend on references or context are recomputed. Retrieval is repeated (it is deterministic
    for an unchanged index), and a changed retrieval result is reported.
    """
    qs = {q["id"]: q for q in data["questions"]}
    names = args.names or sorted(p.name[:-len("_summary.json")] for p in RESULTS.glob("*_summary.json"))
    for name in names:
        old = json.load(open(RESULTS / f"{name}_summary.json", encoding="utf-8"))
        with open(RESULTS / f"{name}_answers.jsonl", encoding="utf-8") as fh:
            saved = [json.loads(line) for line in fh]
        results, changed = [], []
        for r in saved:
            q = qs[r["id"]]
            if q["question"] != r["question"]:
                raise SystemExit(f"{r['id']}: the question text changed, run e2e again instead of rescoring")
            ctx = post(f"{RETRIEVAL}/search", {"question": q["question"], "top_k": old["top_k"],
                                               "collection": old["collection"],
                                               "route_documents": old.get("routing") == "on"})["results"]
            pages = [f"{c['document_name']}#p{c['page_number']}" for c in ctx]
            if r["retrieved_sources"] and set(r["retrieved_sources"]) != set(pages):
                changed.append(r["id"])
            body = {"answer": r["answer"], "abstained": r["abstained"], "_contexts": ctx}
            if r["error"]:
                body["_error"] = r["error"]
            new = evaluate_one(q, body, data)
            for k in ("latency_s", "wall_s", "prompt_tokens", "completion_tokens", "cost_usd", "retrieved_sources"):
                new[k] = r[k]
            results.append(new)
        summary = summarise(results, name, old["model"], old["top_k"], old["collection"],
                            old["wall_clock_s"], old["run_at"])
        summary["routing"] = old.get("routing", "off")  # runs saved before routing existed
        print(f"\n{name}: retrieval differs from the original run for {changed or 'no question'}")
        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"):
            print(f"  {k:20s} {old[k]} -> {summary[k]}")
        if not args.dry_run:
            summary["rescored_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            save_e2e(results, summary)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--collections", nargs="+", default=["insurance_documents"])
    r.add_argument("--top-k", type=int, nargs="+", default=[3, 5, 10])
    r.add_argument("--routing", choices=["on", "off"], default="on", help="policy routing in the retrieval service")
    r.add_argument("--name")
    e = sub.add_parser("e2e")
    e.add_argument("--name", required=True)
    e.add_argument("--model")
    e.add_argument("--top-k", type=int, default=5)
    e.add_argument("--collection")
    e.add_argument("--workers", type=int, default=1, help="parallel evaluation workers")
    e.add_argument("--pacing", type=float, default=0, help="seconds to sleep after each question")
    e.add_argument("--max-attempts", type=int, default=6)
    e.add_argument("--backoff", type=float, default=30)
    e.add_argument("--limit", type=int)
    e.add_argument("--ids", nargs="+", help="spot check: ask only these question ids, save answers without a summary")
    s = sub.add_parser("rescore", help="re-score saved answers against the current references (no LLM calls)")
    s.add_argument("--names", nargs="+", help="config names (default: all saved configs)")
    s.add_argument("--dry-run", action="store_true", help="print old -> new scores without saving")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    data = json.load(open(DATASET, encoding="utf-8"))
    if args.mode == "retrieval":
        run_retrieval(args, data)
    elif args.mode == "rescore":
        run_rescore(args, data)
    else:
        run_e2e(args, data)


if __name__ == "__main__":
    main()
