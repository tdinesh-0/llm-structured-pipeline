from types import SimpleNamespace
import batch_extractor
from schemas import JobBatch


def test_extract_job_batch_returns_multiple_jobs(monkeypatch):
    fake_batch_json = """
    {
      "jobs": [
        {
          "title": "AI Automation Engineer",
          "experience_years": 1,
          "work_mode": "remote",
          "skills": [" Python ", "FastAPI", "python"],
          "salary": {
            "min_salary": 800000,
            "max_salary": 1200000,
            "currency": "INR"
          }
        },
        {
          "title": "Data Analyst",
          "experience_years": 0,
          "work_mode": "onsite",
          "skills": ["SQL", "Excel"],
          "salary": null
        }
      ],
      "total_found": 2
    }
    """

    class DummyModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=fake_batch_json)

    class DummyClient:
        def __init__(self, api_key=None):
            self.models = DummyModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(batch_extractor.genai, "Client", DummyClient)

    result = batch_extractor.extract_job_batch("Two roles in text")

    assert isinstance(result, JobBatch)
    assert result.total_found == 2
    assert len(result.jobs) == 2
    assert result.jobs[0].skills == ["python", "fastapi"]
    assert result.jobs[1].salary is None
