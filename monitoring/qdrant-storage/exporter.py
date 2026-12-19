"""Prometheus exporter for the disk space used by each Qdrant node.

Qdrant's own /metrics has vector counts, latency and memory but no disk usage, so this
container mounts the three Qdrant volumes read-only under /data/<node> and measures them.
Allocated blocks are counted (like `du`), because Qdrant pre-allocates sparse files whose
apparent size is far larger than the space they really use. Standard library only.
"""
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = "/data"
CACHE_SECONDS = 30
_cache = (0.0, b"")


def allocated_bytes(path):
    total = 0
    for folder, _, files in os.walk(path):
        for path_ in [folder] + [os.path.join(folder, name) for name in files]:
            try:
                total += os.lstat(path_).st_blocks * 512
            except FileNotFoundError:  # Qdrant replaced the file while we were walking
                pass
    return total


def render():
    out = ["# HELP ragops_qdrant_storage_bytes Disk space used by a Qdrant node.",
           "# TYPE ragops_qdrant_storage_bytes gauge"]
    per_collection = ["# HELP ragops_qdrant_collection_storage_bytes Disk space used by one collection on a Qdrant node.",
                      "# TYPE ragops_qdrant_collection_storage_bytes gauge"]
    for node in sorted(os.listdir(ROOT)):
        out.append(f'ragops_qdrant_storage_bytes{{node="{node}"}} {allocated_bytes(os.path.join(ROOT, node))}')
        collections = os.path.join(ROOT, node, "collections")
        for name in sorted(os.listdir(collections)) if os.path.isdir(collections) else []:
            size = allocated_bytes(os.path.join(collections, name))
            per_collection.append(f'ragops_qdrant_collection_storage_bytes{{node="{node}",collection="{name}"}} {size}')
    disk = os.statvfs(ROOT + "/" + sorted(os.listdir(ROOT))[0])
    tail = ["# HELP ragops_qdrant_disk_free_bytes Free space on the disk that holds the Qdrant volumes.",
            "# TYPE ragops_qdrant_disk_free_bytes gauge",
            f"ragops_qdrant_disk_free_bytes {disk.f_bavail * disk.f_frsize}"]
    return ("\n".join(out + per_collection + tail) + "\n").encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global _cache
        if time.time() - _cache[0] > CACHE_SECONDS:
            _cache = (time.time(), render())
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(_cache[1])

    def log_message(self, *args):  # no access log line per scrape
        pass


if __name__ == "__main__":
    HTTPServer(("", 9105), Handler).serve_forever()
