"""
Bulk-ingest every PDF in a folder through the Ingestion service, using several
parallel workers (offline pipeline). Duplicates are skipped by the service.

Usage (PowerShell, project root, venv active):
    python scripts\\ingest_all.py                      # data\\raw -> default collection
    python scripts\\ingest_all.py --workers 4 --force  # re-index everything
    python scripts\\ingest_all.py --chunk-tokens 512 --overlap 0.1 --collection exp_512_10
"""

import argparse
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def ingest(url, path, params):
    start = time.perf_counter()
    with open(path, "rb") as fh:
        r = requests.post(f"{url}/ingest", files={"file": (path.name, fh, "application/pdf")},
                          params=params, timeout=1800)
    elapsed = time.perf_counter() - start
    try:
        body = r.json()
    except ValueError:
        body = {"detail": r.text[:200]}
    return path.name, r.status_code, body, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--folder", default="data/raw")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk-tokens", type=int)
    ap.add_argument("--overlap", type=float)
    ap.add_argument("--collection")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    params = {}
    if args.chunk_tokens:
        params["chunk_tokens"] = args.chunk_tokens
    if args.overlap is not None:
        params["overlap"] = args.overlap
    if args.collection:
        params["collection"] = args.collection
    if args.force:
        params["force"] = "true"

    files = sorted(pathlib.Path(args.folder).glob("*.pdf"))
    print(f"Ingesting {len(files)} PDFs with {args.workers} workers, params={params}")
    t0 = time.perf_counter()
    total_chunks = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(ingest, args.url, f, params) for f in files]
        for fut in as_completed(futures):
            name, code, body, elapsed = fut.result()
            status = body.get("status", body.get("detail"))
            chunks = body.get("total_chunks", 0) or 0
            total_chunks += chunks
            print(f"  [{code}] {name}: {status} chunks={chunks} pages={body.get('total_pages')} "
                  f"methods={body.get('extraction_methods')} {elapsed:.1f}s")
    wall = time.perf_counter() - t0
    print(f"Done: {total_chunks} chunks in {wall:.1f}s ({total_chunks / wall:.2f} chunks/s)")


if __name__ == "__main__":
    main()
