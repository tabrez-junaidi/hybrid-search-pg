"""Load data/docs.jsonl into Postgres.

    python scripts/ingest.py data/docs.jsonl
"""
import json
import sys

from sentence_transformers import SentenceTransformer

from hybrid.store import connect, upsert

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main(path):
    docs = [json.loads(line) for line in open(path) if line.strip()]
    model = SentenceTransformer(MODEL)
    embs = model.encode([d["title"] + "\n" + d["body"] for d in docs], normalize_embeddings=True)
    conn = connect()
    upsert(conn, [(d["id"], d["title"], d["body"], e) for d, e in zip(docs, embs)])
    print(f"loaded {len(docs)} chunks")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/docs.jsonl")
