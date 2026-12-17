from types import SimpleNamespace
import rag_pipeline


def test_chunk_text_creates_overlapping_chunks():
    text = "Alpha beta gamma delta. " * 25
    chunks = rag_pipeline.chunk_text(text, chunk_size=80, overlap=20)

    assert len(chunks) >= 3
    assert all(len(c) <= 80 for c in chunks)


def test_answer_with_rag_retrieves_and_cites(monkeypatch):
    chunks = ["Use Semaphore to cap concurrency.", "Use Pydantic for schemas."]
    vectors = {
        chunks[0]: [1.0, 0.0],
        chunks[1]: [0.0, 1.0],
        "How to cap concurrency?": [0.95, 0.05],
    }

    monkeypatch.setattr(
        rag_pipeline,
        "embed_texts",
        lambda texts, task_type="RETRIEVAL_DOCUMENT": [vectors[t] for t in texts],
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class DummyModels:
        def generate_content(self, model, contents, config):
            assert "Use Semaphore to cap concurrency." in contents
            return SimpleNamespace(text="Cap concurrency using Semaphore [Chunk 1].")

    class DummyClient:
        def __init__(self, api_key=None):
            self.models = DummyModels()

    monkeypatch.setattr(rag_pipeline.genai, "Client", DummyClient)

    out = rag_pipeline.answer_with_rag("How to cap concurrency?", chunks, top_k=1)
    assert "[Chunk 1]" in out["answer"]
    assert len(out["sources"]) == 1
    assert out["sources"][0]["chunk_id"] == 1
