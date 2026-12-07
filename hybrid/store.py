import os

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from hybrid.fusion import rrf

DSN = os.environ.get("HYBRID_DSN", "postgresql://postgres:postgres@localhost:5433/hybrid")


def connect():
    conn = psycopg.connect(DSN, autocommit=True)
    register_vector(conn)
    return conn


def upsert(conn, rows):
    """rows: iterable of (id, title, body, embedding ndarray)"""
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO chunks (id, title, body, embedding) VALUES (%s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title,
                   body = EXCLUDED.body, embedding = EXCLUDED.embedding""",
            rows,
        )


def text_search(conn, query: str, limit: int) -> list[str]:
    sql = """SELECT id FROM chunks, websearch_to_tsquery('english', %s) q
             WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s"""
    with conn.cursor() as cur:
        cur.execute(sql, (query, limit))
        return [r[0] for r in cur.fetchall()]


def vector_search(conn, emb: np.ndarray, limit: int) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT %s", (emb, limit))
        return [r[0] for r in cur.fetchall()]


def hybrid_search(conn, query: str, emb: np.ndarray, limit: int = 10, pool: int = 30) -> list[str]:
    # both searches run on the same connection one after another; with a pool
    # you could run them concurrently, it barely matters at this size
    fused = rrf([text_search(conn, query, pool), vector_search(conn, emb, pool)])
    return [doc_id for doc_id, _ in fused[:limit]]
