import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError
from schemas import JobBatch

load_dotenv()

MODEL_ID = "gemini-3.8-flash"

SYSTEM_INSTRUCTION = """
You are a precise recruitment data extraction engine.
Rules:
1. Extract every distinct job posting present in the input text into `jobs`, and set `total_found` to `len(jobs)`.
2. Normalize `work_mode` strictly to `remote`, `hybrid`, or `onsite` when clearly stated; otherwise use `onsite`.
3. Convert salary mentions like `LPA` (Lakhs Per Annum) into exact annual numeric amounts (e.g., `12 LPA` -> `1200000`) and set `currency` to `"INR"` for INR/LPA/lakhs/rupees. If salary is not disclosed or negotiable, set `salary` to `null`.
4. Never invent missing facts. Keep `title` concise and accurate.
""".strip()

FEW_SHOT_CONTENTS = [
    types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text=(
                    "We need a Backend Engineer in Bengaluru (hybrid), 2-4 yrs exp, "
                    "Python, SQL, Docker, python. Package: 10-15 LPA."
                )
            )
        ],
    ),
    types.Content(
        role="model",
        parts=[
            types.Part.from_text(
                text="""{
  "jobs": [
    {
      "title": "Backend Engineer",
      "experience_years": 2,
      "work_mode": "hybrid",
      "skills": ["python", "sql", "docker"],
      "salary": {
        "min_salary": 1000000,
        "max_salary": 1500000,
        "currency": "INR"
      }
    }
  ],
  "total_found": 1
}"""
            )
        ],
    ),
]


def extract_job_batch(raw_text: str, retries: int = 3) -> JobBatch:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
    contents = [
        *FEW_SHOT_CONTENTS,
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Extract all job postings from:\n\n{raw_text}")],
        ),
    ]

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=JobBatch,
                ),
            )

            if not response.text:
                raise RuntimeError("Model returned an empty response.")

            return JobBatch.model_validate_json(response.text)
        except ServerError:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError("Unreachable")


if __name__ == "__main__":
    multi_post_text = """
    1) Hiring AI Automation Engineer (remote), 1+ year experience.
       Skills: Python, FastAPI, Pydantic, python. CTC: 8 to 12 LPA.

    2) Data Analyst needed at Guntur onsite office, 0-2 years experience.
       Skills: SQL, Excel, Python. Salary not disclosed.
    """

    batch = extract_job_batch(multi_post_text)
    print(batch.model_dump_json(indent=2))
