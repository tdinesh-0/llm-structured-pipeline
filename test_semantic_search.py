import pytest
import semantic_search


def test_cosine_similarity_identifies_closest_vector():
    target = [1.0, 0.0, 0.0]
    close_vec = [0.9, 0.1, 0.0]
    orthogonal_vec = [0.0, 1.0, 0.0]

    assert semantic_search.cosine_similarity(target, close_vec) > semantic_search.cosine_similarity(
        target, orthogonal_vec
    )
    assert semantic_search.cosine_similarity(target, target) == pytest.approx(1.0)


def test_search_documents_ranks_by_similarity(monkeypatch):
    fake_vectors = {
        "Doc A": [1.0, 0.0],
        "Doc B": [0.0, 1.0],
        "Find similar items": [0.95, 0.05],
    }

    def fake_embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
        return [fake_vectors[t] for t in texts]

    monkeypatch.setattr(semantic_search, "embed_texts", fake_embed_texts)

    results = semantic_search.search_documents("Find similar items", ["Doc A", "Doc B"], top_k=2)

    assert len(results) == 2
    assert results[0]["document"] == "Doc A"
    assert results[0]["score"] > results[1]["score"]
