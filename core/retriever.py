import json
import re
from pathlib import Path

from core.database import database

CORPUS_JSON_PATH = Path("data/processed/korpus_hukum.json")
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_embedder = None

PAGE_CONTINUATION_SUFFIX = re.compile(
    r"\s+(?:Pasal\s+\d+[A-Z]?\s+|[a-z]\.\s+[^.\r\n]*?)"
    r"(?:\.\s*){2,}\s*$",
    re.IGNORECASE,
)
_CORPUS_TEXT_CACHE: dict[str, str] = {}
_CORPUS_CACHE_SIGNATURE: tuple[int, int] | None = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def clean_page_continuation(text: str) -> str:
    return PAGE_CONTINUATION_SUFFIX.sub("", text).strip()


def processed_article_texts() -> dict[str, str]:
    global _CORPUS_TEXT_CACHE, _CORPUS_CACHE_SIGNATURE
    try:
        stat = CORPUS_JSON_PATH.stat()
    except FileNotFoundError:
        return {}

    signature = (stat.st_mtime_ns, stat.st_size)
    if signature != _CORPUS_CACHE_SIGNATURE:
        with CORPUS_JSON_PATH.open("r", encoding="utf-8") as file:
            corpus = json.load(file)
        texts = {}
        for article in corpus:
            article_id = article.get("id")
            text = article.get("teks_verbatim", article.get("teks", ""))
            if article_id and text and article_id not in texts:
                texts[article_id] = clean_page_continuation(text)
        _CORPUS_TEXT_CACHE = texts
        _CORPUS_CACHE_SIGNATURE = signature
    return _CORPUS_TEXT_CACHE


def _load_article_rows(source_filter: str | None = None) -> list[dict]:
    with database() as connection:
        if source_filter:
            return connection.execute(
                """
                SELECT id, sumber, bab, pasal, teks, embedding
                FROM articles WHERE sumber = ?
                """,
                (source_filter,),
            ).fetchall()
        return connection.execute(
            "SELECT id, sumber, bab, pasal, teks, embedding FROM articles"
        ).fetchall()


def retrieve_articles(
    query: str, top_k: int = 3, source_filter: str | None = None
):
    import numpy as np

    rows = _load_article_rows(source_filter)
    if not rows:
        return []

    query_vector = _get_embedder().encode(
        [query], normalize_embeddings=True
    )[0].astype(np.float32)
    matrix = np.array(
        [json.loads(row["embedding"]) for row in rows], dtype=np.float32
    )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms
    similarities = matrix @ query_vector

    top_indices = np.argsort(-similarities)[:top_k]
    corpus_texts = processed_article_texts()

    items = []
    for index in top_indices:
        row = rows[int(index)]
        similarity = float(similarities[index])
        items.append({
            "id": row["id"],
            "sumber": row["sumber"],
            "bab": row["bab"],
            "pasal": row["pasal"],
            "teks": corpus_texts.get(
                row["id"], clean_page_continuation(row["teks"] or "")
            ),
            "distance": 1.0 - similarity,
        })
    return items


def get_article_by_id(article_id: str) -> dict[str, str] | None:
    with database() as connection:
        row = connection.execute(
            """
            SELECT id, sumber, bab, pasal, teks
            FROM articles WHERE id = ?
            """,
            (article_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "sumber": row["sumber"],
        "bab": row["bab"],
        "pasal": row["pasal"],
        "teks": clean_page_continuation(row["teks"] or ""),
    }


def get_source_article_counts() -> dict[str, int]:
    with database() as connection:
        rows = connection.execute(
            "SELECT sumber, COUNT(*) AS total FROM articles GROUP BY sumber"
        ).fetchall()
    return {row["sumber"]: row["total"] for row in rows}


def source_has_articles(source: str) -> bool:
    with database() as connection:
        row = connection.execute(
            "SELECT 1 AS found FROM articles WHERE sumber = ? LIMIT 1",
            (source,),
        ).fetchone()
    return row is not None


def index_articles(articles: list[dict[str, str]]) -> int:
    unique_articles = {article["id"]: article for article in articles}
    if not unique_articles:
        raise ValueError("Dokumen tidak berisi pasal yang dapat diindeks.")

    documents = [article["teks_verbatim"] for article in unique_articles.values()]
    embeddings = _get_embedder().encode(
        documents, show_progress_bar=True, normalize_embeddings=True
    )

    with database() as connection:
        for article, vector in zip(unique_articles.values(), embeddings):
            connection.execute(
                """
                INSERT INTO articles
                    (id, sumber, bab, pasal, teks, embedding, embedding_model)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON DUPLICATE KEY UPDATE
                    sumber = VALUES(sumber),
                    bab = VALUES(bab),
                    pasal = VALUES(pasal),
                    teks = VALUES(teks),
                    embedding = VALUES(embedding),
                    embedding_model = VALUES(embedding_model)
                """,
                (
                    article["id"],
                    article["sumber"],
                    article["bab"],
                    article["pasal"],
                    article["teks_verbatim"],
                    json.dumps(vector.tolist()),
                    EMBEDDING_MODEL_NAME,
                ),
            )
    return len(unique_articles)


def remove_source_articles(source: str) -> None:
    with database() as connection:
        connection.execute("DELETE FROM articles WHERE sumber = ?", (source,))
