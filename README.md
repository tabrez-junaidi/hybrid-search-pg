# hybrid-search-pg

Hybrid retrieval on plain Postgres: full-text search and pgvector, merged with reciprocal rank fusion, plus a tiny eval so you can see whether the hybrid actually beats either one alone on your data.

I built this to try out the approach outside work on a dataset I can share. The docs in `data/` are made-up help-centre articles for an imaginary support tool, and the 12 questions are written the way customers actually type (short, no punctuation, wrong words).

## Setup

```bash
docker compose up -d          # Postgres 16 + pgvector on port 5433, schema applied on first start
pip install -e ".[dev]"
python -m scripts.ingest data/docs.jsonl
python -m scripts.evaluate data/questions.jsonl -k 3
```

Set `HYBRID_DSN` if your database is somewhere else.

## How it works

- `schema.sql` keeps a generated `tsvector` column (title weighted above body) with a GIN index, and a 384-dim embedding column with an HNSW index.
- Text search uses `websearch_to_tsquery` and `ts_rank_cd`. This is not real BM25 (Postgres doesn't do IDF), but it behaves close enough for short chunks. If you need actual BM25 inside Postgres, look at ParadeDB's pg_search.
- Vector search is cosine distance on `all-MiniLM-L6-v2` embeddings.
- Each retriever returns its top 30, then `hybrid/fusion.py` merges them with RRF (k=60). RRF uses ranks only, so you don't have to normalise ts_rank against cosine distance.

## Tests

```bash
pytest
```

The tests cover fusion and the metrics and don't need a database.

## Not done

- No reranker step. On a real corpus a cross-encoder over the fused top 20 helps more than tuning RRF weights.
- 12 questions is far too few to trust a number. It is there to show the shape of the eval, not to prove anything.
