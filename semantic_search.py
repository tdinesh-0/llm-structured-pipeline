import math
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBEDDING_MODEL_ID = "gemini-embedding-001"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        raise ValueError("Vectors must be non-empty and of equal length.")

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Generate embeddings for a list of strings using the google-genai SDK."""
    if not texts:
        return []

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL_ID,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )

    embeddings = getattr(response, "embeddings", None) or []
    vectors: list[list[float]] = []
    for item in embeddings:
        values = getattr(item, "values", None)
        if not values:
            raise RuntimeError("Embedding response missing vector values.")
        vectors.append(list(values))

    if len(vectors) != len(texts):
        raise RuntimeError("Mismatch between input texts count and returned embeddings.")
    return vectors


def search_documents(query: str, documents: list[str], top_k: int = 3) -> list[dict]:
    """Rank documents by semantic similarity to the user query."""
    if not documents:
        return []

    doc_vectors = embed_texts(documents, task_type="RETRIEVAL_DOCUMENT")
    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

    scored: list[dict] = []
    for idx, (doc, vec) in enumerate(zip(documents, doc_vectors)):
        score = cosine_similarity(query_vector, vec)
        scored.append(
            {
                "index": idx,
                "score": round(score, 4),
                "document": doc,
            }
        )

    scored.sort(key=lambda row: row["score"], reverse=True)
    return scored[: max(1, top_k)]


if __name__ == "__main__":
    knowledge_base = [
        "Use Pydantic v2 models and model_validate_json to enforce strict types on LLM outputs.",
        "Use asyncio.Semaphore with client.aio or worker threads to cap concurrent API calls and avoid 429 limits.",
        "Configure .env with GEMINI_API_KEY and keep secrets out of Git commits using .gitignore.",
        "Use client.chats.create to preserve conversation history across follow-up prompts.",
        "Generate embeddings and compare cosine similarity for semantic search over notes and FAQs.",
    ]

    user_query = "How do I find similar notes without exact keyword matches?"
    matches = search_documents(user_query, knowledge_base, top_k=3)

    print(f"Query: {user_query}\n", flush=True)
    for rank, item in enumerate(matches, start=1):
        print(f"{rank}. [score={item['score']}] {item['document']}", flush=True)
