"""Compare text-only, vector-only and hybrid retrieval on a question set.

    python scripts/evaluate.py data/questions.jsonl -k 3
"""
import argparse
import json

from sentence_transformers import SentenceTransformer

from hybrid.metrics import recall_at_k, reciprocal_rank
from hybrid.store import connect, hybrid_search, text_search, vector_search
from scripts.ingest import MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions")
    parser.add_argument("-k", type=int, default=3)
    opts = parser.parse_args()

    qs = [json.loads(line) for line in open(opts.questions) if line.strip()]
    model = SentenceTransformer(MODEL)
    conn = connect()

    modes = {
        "text": lambda q, e: text_search(conn, q, 10),
        "vector": lambda q, e: vector_search(conn, e, 10),
        "hybrid": lambda q, e: hybrid_search(conn, q, e, 10),
    }
    totals = {m: [0.0, 0.0] for m in modes}
    misses = []
    for item in qs:
        emb = model.encode(item["q"], normalize_embeddings=True)
        rel = set(item["relevant"])
        for name, fn in modes.items():
            got = fn(item["q"], emb)
            totals[name][0] += recall_at_k(got, rel, opts.k)
            totals[name][1] += reciprocal_rank(got, rel)
            if name == "hybrid" and not rel & set(got[: opts.k]):
                misses.append((item["q"], got[: opts.k]))

    print(f"{'mode':8} recall@{opts.k}   MRR")
    for name, (r, mrr) in totals.items():
        print(f"{name:8} {r / len(qs):8.2f} {mrr / len(qs):6.2f}")
    if misses:
        print("\nhybrid misses:")
        for q, got in misses:
            print(f"  {q!r} -> {got}")


if __name__ == "__main__":
    main()
