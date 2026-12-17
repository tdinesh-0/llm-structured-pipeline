from fastapi.testclient import TestClient
import api_server
from schemas import JobPosting

client = TestClient(api_server.app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_extract_endpoint(monkeypatch):
    monkeypatch.setattr(
        api_server,
        "extract_job_from_text",
        lambda text: JobPosting(
            title="Python AI Engineer",
            experience_years=2,
            work_mode="remote",
            skills=["python", "fastapi"],
            salary=None,
        ),
    )

    resp = client.post("/extract", json={"text": "Remote Python AI Engineer, 2 yrs, Python, FastAPI"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["title"] == "Python AI Engineer"
    assert body["work_mode"] == "remote"


def test_search_endpoint_uses_store(tmp_path, monkeypatch):
    store = tmp_path / "store.json"
    store.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(
        api_server,
        "query_index",
        lambda query, store_path, top_k: [
            {"chunk_id": 1, "source": "notes.txt", "score": 0.91, "text": "Cached embeddings chunk"}
        ],
    )

    resp = client.post(
        "/search",
        json={"query": "embeddings", "top_k": 1, "store_path": str(store)},
    )
    assert resp.status_code == 200
    assert resp.json()["results"][0]["chunk_id"] == 1
