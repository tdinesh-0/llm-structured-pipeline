import pytest
from pydantic import ValidationError
from schemas import JobPosting


def test_valid_job_posting():
    job = JobPosting.model_validate(
        {
            "title": "AI Automation Engineer",
            "experience_years": 2,
            "work_mode": "remote",
            "skills": [" Python ", "Pydantic", "python", "  "],
            "salary": {"min_salary": 600000, "max_salary": 1200000, "currency": "INR"},
        }
    )
    assert job.skills == ["python", "pydantic"]
    assert job.salary is not None
    assert job.salary.max_salary == 1200000


def test_default_values():
    job = JobPosting.model_validate({"title": "Backend Intern"})
    assert job.work_mode == "onsite"
    assert job.experience_years is None
    assert job.skills == []


def test_invalid_work_mode_raises():
    with pytest.raises(ValidationError):
        JobPosting.model_validate({"title": "Developer", "work_mode": "wfh_only"})


def test_negative_salary_raises():
    with pytest.raises(ValidationError):
        JobPosting.model_validate(
            {
                "title": "Developer",
                "salary": {"min_salary": -50000, "max_salary": 500000},
            }
        )


def test_missing_title_raises():
    with pytest.raises(ValidationError):
        JobPosting.model_validate({"work_mode": "hybrid"})