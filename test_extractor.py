from types import SimpleNamespace
import structured_extractor
from schemas import JobPosting


def test_extract_job_posting_normalizes_and_validates(monkeypatch):
    fake_json = """
    {
      "title": "ML Engineer",
      "experience_years": 2,
      "work_mode": "remote",
      "skills": [" Python ", "FastAPI", "python"],
      "salary": {
        "min_salary": 800000,
        "max_salary": 1500000,
        "currency": "INR"
      }
    }
    """

    class DummyModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=fake_json)

    class DummyClient:
        def __init__(self, api_key=None):
            self.models = DummyModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(structured_extractor.genai, "Client", DummyClient)

    job = structured_extractor.extract_job_posting("Remote ML Engineer, 2 yrs, Python/FastAPI")

    assert isinstance(job, JobPosting)
    assert job.title == "ML Engineer"
    assert job.skills == ["python", "fastapi"]
    assert job.salary is not None
    assert job.salary.max_salary == 1500000