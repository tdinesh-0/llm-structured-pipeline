import vector_store


def test_build_load_and_query_index(tmp_path, monkeypatch):
    store_file = tmp_path / "test_store.json"
    fake_vectors = {
        "Cache embeddings locally.": [1.0, 0.0],
        "Keep API keys in .env.": [0.0, 1.0],
        "How to cache embeddings?": [0.95, 0.05],
    }

    def fake_embed(texts, task_type="RETRIEVAL_DOCUMENT"):
        return [fake_vectors[t] for t in texts]

    monkeypatch.setattr(vector_store, "embed_texts", fake_embed)
    monkeypatch.setattr(
        vector_store,
        "chunk_text",
        lambda text, chunk_size=210, overlap=35: ["Cache embeddings locally.", "Keep API keys in .env."],
    )

    saved = vector_store.build_and_save_index("dummy", "notes.txt", store_path=store_file)
    assert len(saved) == 2
    assert store_file.exists()

    hits = vector_store.query_index("How to cache embeddings?", store_path=store_file, top_k=1)
    assert len(hits) == 1
    assert hits[0]["text"] == "Cache embeddings locally."
    assert hits[0]["source"] == "notes.txt"
