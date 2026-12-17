import json
from pathlib import Path
from rag_pipeline import chunk_text
from semantic_search import cosine_similarity, embed_texts

DEFAULT_STORE_PATH = Path("knowledge_store.json")


def build_and_save_index(
    text: str,
    source_name: str,
    store_path: Path = DEFAULT_STORE_PATH,
    chunk_size: int = 210,
    overlap: int = 35,
) -> list[dict]:
    """Chunk text, generate embeddings once, and persist them to a local JSON store."""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []

    vectors = embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
    records = [
        {
            "chunk_id": idx,
            "source": source_name,
            "text": chunk,
            "embedding": vec,
        }
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors), start=1)
    ]

    store_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_index(store_path: Path = DEFAULT_STORE_PATH) -> list[dict]:
    """Load saved chunks and embeddings from disk."""
    if not store_path.exists():
        raise FileNotFoundError(f"Vector store not found: {store_path}")
    return json.loads(store_path.read_text(encoding="utf-8"))


def query_index(
    query: str,
    store_path: Path = DEFAULT_STORE_PATH,
    top_k: int = 3,
) -> list[dict]:
    """Embed only the query and rank pre-saved chunks from disk."""
    records = load_index(store_path)
    if not records:
        return []

    query_vec = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    scored: list[dict] = []
    for rec in records:
        score = cosine_similarity(query_vec, rec["embedding"])
        scored.append(
            {
                "chunk_id": rec["chunk_id"],
                "source": rec["source"],
                "score": round(score, 4),
                "text": rec["text"],
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: max(1, top_k)]


if __name__ == "__main__":
    sample_doc = """
    FastAPI is commonly used to expose structured LLM extractors and RAG endpoints as REST APIs.
    Always keep GEMINI_API_KEY in .env and never commit .env or generated secret files to GitHub.
    Caching document embeddings in a local JSON or vector database avoids redundant API calls
    and keeps repeated search queries fast and well within free-tier rate limits.
    """

    store_file = Path("knowledge_store.json")
    if not store_file.exists():
        saved = build_and_save_index(sample_doc, source_name="project_notes.txt", store_path=store_file)
        print(f"Indexed and saved {len(saved)} chunks to {store_file}\n", flush=True)
    else:
        print(f"Loaded existing index from {store_file} (no re-embedding needed)\n", flush=True)

    user_q = "Why should I cache document embeddings?"
    hits = query_index(user_q, store_path=store_file, top_k=2)
    print(f"Query: {user_q}\n", flush=True)
    for hit in hits:
        print(f"- [Chunk {hit['chunk_id']} | {hit['source']} | score={hit['score']}] {hit['text']}", flush=True)
