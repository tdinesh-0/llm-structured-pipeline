import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from pydantic import ValidationError
from schemas import JobPosting

load_dotenv()

MODEL_ID = "gemini-3.8-flash"


def extract_job_posting(raw_text: str, retries: int = 3) -> JobPosting:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=f"Extract structured job posting details from this text:\n\n{raw_text}",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=JobPosting,
                ),
            )

            if not response.text:
                raise RuntimeError("Model returned an empty response.")

            return JobPosting.model_validate_json(response.text)
        except ServerError:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError("Unreachable")


if __name__ == "__main__":
    samples = [
        (
            "Hiring Senior Python & AI Engineer for remote work. "
            "Looking for 3+ years experience. Skills needed: Python, FastAPI, Pydantic, python. "
            "CTC is around 14 LPA to 22 LPA in INR."
        ),
        (
            "Looking for a data analyst in Hyderabad hybrid office, 1-2 years exp, "
            "SQL, Excel, Power BI. Salary not disclosed."
        ),
        (
            "Urgent!! Junior Backend Dev (0-1 yr) onsite at Guntur branch. "
            "Must know Python, SQL, Git, python. Pay negotiable."
        ),
    ]

    for idx, post in enumerate(samples, start=1):
        try:
            result = extract_job_posting(post)
            print(f"\n--- Sample {idx} ---")
            print(result.model_dump_json(indent=2))
        except ValidationError as exc:
            print(f"\n--- Sample {idx} ValidationError ---")
            print(exc)