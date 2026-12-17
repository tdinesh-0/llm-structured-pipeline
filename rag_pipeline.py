import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError
from semantic_search import cosine_similarity, embed_texts

load_dotenv()

MODEL_ID = "gemini-3.8-flash"


def chunk_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    """Split text into overlapping character chunks without cutting words mid-token if avoidable."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + (chunk_size // 2):
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def retrieve_top_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[dict]:
    """Rank chunks by semantic similarity to the query."""
    if not chunks:
        return []

    chunk_vectors = embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

    ranked: list[dict] = []
    for idx, (chunk, vec) in enumerate(zip(chunks, chunk_vectors), start=1):
        score = cosine_similarity(query_vector, vec)
        ranked.append(
            {
                "chunk_id": idx,
                "score": round(score, 4),
                "text": chunk,
            }
        )

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[: max(1, top_k)]


def answer_with_rag(question: str, chunks: list[str], top_k: int = 3, retries: int = 2) -> dict:
    """Retrieve top chunks and generate a grounded answer citing [Chunk N]."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    retrieved = retrieve_top_chunks(question, chunks, top_k=top_k)
    context_block = "\n\n".join(
        f"[Chunk {item['chunk_id']} | score={item['score']}]: {item['text']}"
        for item in retrieved
    )

    prompt = (
        "Answer the user's question using ONLY the provided context chunks.\n"
        "Cite supporting chunks inline like [Chunk 1]. If the answer is not in the "
        "context, say clearly that the provided context does not contain enough information.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=(
            "You are a strict, grounded technical assistant. Never fabricate facts outside "
            "the retrieved chunks and always include [Chunk N] citations."
        ),
    )

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=config,
            )
            return {
                "answer": (response.text or "").strip(),
                "sources": retrieved,
            }
        except (ServerError, APIError) as exc:
            status_code = getattr(exc, "code", None)
            is_retryable = isinstance(exc, ServerError) or status_code in (429, 500, 502, 503, 504)
            if not is_retryable or attempt == retries:
                raise

    raise RuntimeError("Unreachable")


if __name__ == "__main__":
    sample_handbook = """
    Structured extraction pipelines use Pydantic v2 schemas and model_validate_json to validate
    model output before saving to databases or downstream workflows.
    When processing many independent items, use asyncio.Semaphore to limit concurrent requests
    and catch 429 rate-limit errors with backoff retries.
    Multi-turn assistants use chat sessions to retain earlier context while executing Python tools
    for exact math and conversions instead of mental estimation.
    Retrieval-augmented generation splits reference notes into chunks, ranks relevant chunks with
    embeddings and cosine similarity, and grounds answers with chunk citations.
    """

    chunks = chunk_text(sample_handbook, chunk_size=210, overlap=35)
    query = "How should I handle rate limits and keep answers grounded in source chunks?"
    outcome = answer_with_rag(query, chunks, top_k=2)

    print(f"Total chunks created: {len(chunks)}\n", flush=True)
    print(f"Answer:\n{outcome['answer']}\n", flush=True)
    print("Retrieved Sources:", flush=True)
    for src in outcome["sources"]:
        print(f"  - [Chunk {src['chunk_id']}] (score={src['score']}): {src['text']}", flush=True)
