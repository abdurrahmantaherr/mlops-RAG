"""Seeds Qdrant with a few SYNTHETIC policy snippets so the online pipeline can be demonstrated
and smoke-tested before the real ingestion pipeline is merged.

These snippets are invented for testing. They are NOT the instructor-approved dataset and must
not be used for the evaluation in the report.

Follows docs/INTERFACE_CONTRACT.md exactly: same vector size/distance, payload fields,
deterministic point ids (re-running is idempotent), embeddings obtained from the embedding service.
"""
import os
import sys
import uuid

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDING_URL = os.getenv("EMBEDDING_URL", "http://localhost:8001")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "insurance_policies")
NAMESPACE = uuid.UUID("6f1d2c1e-0000-4000-8000-00000000a001")

DOCS = [
    ("sample_motor", "sample_motor_policy.pdf", 3, "Section 1 - Cover",
     "Motor insurance covers loss of or damage to the insured vehicle caused by accident, collision, fire, "
     "explosion, theft, riot, strike and malicious act. Natural perils such as flood, earthquake, storm and "
     "landslide are covered when the Natural Perils extension is stated in the policy schedule."),
    ("sample_motor", "sample_motor_policy.pdf", 7, "Section 4 - Claims",
     "To claim under a motor policy the insured must submit the duly filled claim form, a copy of the policy "
     "schedule, the driving licence of the driver, the vehicle registration book, the FIR for theft or major "
     "accident and repair estimates from an authorised workshop."),
    ("sample_motor", "sample_motor_policy.pdf", 5, "Section 3 - Exclusions",
     "The company shall not be liable for damage caused while driving under the influence of alcohol or drugs, "
     "without a valid driving licence, wear and tear, mechanical breakdown, or use of the vehicle for racing."),
    ("sample_home", "sample_home_policy.pdf", 2, "Section 1 - Cover",
     "Home insurance covers the building and contents against fire, lightning, explosion, flood, storm and "
     "burglary. Theft is covered only if there is evidence of forcible and violent entry into the premises."),
    ("sample_home", "sample_home_policy.pdf", 4, "Section 2 - Exclusions",
     "Home insurance does not cover war, nuclear risks, wear and tear, deliberate damage by the insured, "
     "loss of cash or jewellery kept outside a locked safe, or damage to property left unoccupied for more than 30 days."),
    ("sample_travel", "sample_travel_policy.pdf", 2, "Section 1 - Medical",
     "International travel insurance covers emergency medical expenses, hospitalisation and medical evacuation "
     "incurred outside the country of residence up to the sum insured shown in the schedule."),
    ("sample_travel", "sample_travel_policy.pdf", 6, "Section 5 - General Conditions",
     "A claim may be rejected if it is not notified within the stated time limit, if the information given was "
     "false or incomplete, if the loss arises from an excluded cause, or if the premium was not paid."),
]


def main() -> int:
    texts = [d[4] for d in DOCS]
    emb = httpx.post(f"{EMBEDDING_URL}/embed", json={"texts": texts, "is_query": False}, timeout=60).json()
    dim = emb["dim"]
    client = QdrantClient(url=QDRANT_URL, api_key=os.getenv("QDRANT_API_KEY") or None)
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    points = []
    for i, ((doc_id, filename, page, section, text), vec) in enumerate(zip(DOCS, emb["embeddings"])):
        points.append(PointStruct(
            id=str(uuid.uuid5(NAMESPACE, f"{doc_id}:{i}")), vector=vec,
            payload={"doc_id": doc_id, "filename": filename, "page": page, "section": section,
                     "chunk_index": i, "text": text}))
    client.upsert(COLLECTION, points=points)
    print(f"seeded {len(points)} synthetic chunks into '{COLLECTION}' (dim={dim}, model={emb['model']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
