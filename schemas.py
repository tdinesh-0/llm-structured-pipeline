from typing import Literal
from pydantic import BaseModel, Field, field_validator


class SalaryRange(BaseModel):
    min_salary: int | None = Field(default=None, description="Minimum annual salary in exact currency units (e.g., 14 LPA -> 1400000)")
    max_salary: int | None = Field(default=None, description="Maximum annual salary in exact currency units (e.g., 22 LPA -> 2200000)")
    currency: str = Field(default="INR", description="Currency code like INR or USD")

    @field_validator("min_salary", "max_salary")
    @classmethod
    def reject_negative_salary(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("Salary cannot be negative.")
        return value


class JobPosting(BaseModel):
    title: str = Field(..., min_length=2, description="Job role title")
    experience_years: int | None = Field(default=None, ge=0, le=40)
    work_mode: Literal["remote", "hybrid", "onsite"] = "onsite"
    skills: list[str] = Field(default_factory=list)
    salary: SalaryRange | None = None

    @field_validator("skills")
    @classmethod
    def normalize_skills(cls, skills: list[str]) -> list[str]:
        cleaned = [s.strip().lower() for s in skills if s and s.strip()]
        return list(dict.fromkeys(cleaned))

class JobBatch(BaseModel):
    jobs: list[JobPosting] = Field(default_factory=list)
    total_found: int = Field(ge=0)
