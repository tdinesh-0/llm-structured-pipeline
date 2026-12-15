import asyncio
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError
from schemas import JobPosting

load_dotenv()

MODEL_ID = "gemini-3.8-flash"


def _extract_sync(client: genai.Client, raw_text: str, retries: int = 2) -> JobPosting:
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
        except (ServerError, APIError) as exc:
            status_code = getattr(exc, "code", None)
            is_retryable = isinstance(exc, ServerError) or status_code in (429, 500, 502, 503, 504)
            if not is_retryable or attempt == retries:
                raise
            time.sleep(2 * attempt)

    raise RuntimeError("Unreachable")


async def extract_single_async(
    client: genai.Client,
    semaphore: asyncio.Semaphore,
    raw_text: str,
    idx: int = 0,
) -> JobPosting:
    async with semaphore:
        print(f"[Post {idx}] Starting request...", flush=True)
        result = await asyncio.to_thread(_extract_sync, client, raw_text)
        print(f"[Post {idx}] Completed.", flush=True)
        return result


async def extract_many_async(
    posts: list[str],
    max_concurrency: int = 2,
) -> list[JobPosting | Exception]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=20000),
    )
    semaphore = asyncio.Semaphore(max_concurrency)

    tasks = [
        extract_single_async(client=client, semaphore=semaphore, raw_text=post, idx=idx)
        for idx, post in enumerate(posts, start=1)
    ]
    return await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    sample_posts = [
        "Senior Python AI Engineer, remote, 3+ yrs, Python, FastAPI, Pydantic, 16-24 LPA INR.",
        "Junior Data Analyst in Hyderabad hybrid office, 1 yr exp, SQL, Excel, Power BI. Salary undisclosed.",
        "Backend Developer onsite at Guntur, 0-2 yrs, Python, SQL, Git, 4-6 LPA INR.",
        "LLM Automation Freelancer, remote, 2 yrs, Python, AsyncIO, REST APIs, 12-18 LPA INR.",
    ]

    start = time.perf_counter()
    results = asyncio.run(extract_many_async(sample_posts, max_concurrency=2))
    elapsed = time.perf_counter() - start

    print(f"\nProcessed {len(sample_posts)} posts in {elapsed:.2f}s (max_concurrency=2)\n")
    for idx, item in enumerate(results, start=1):
        if isinstance(item, Exception):
            print(f"Post {idx} FAILED: {item}")
        else:
            print(f"Post {idx} OK -> {item.title} | {item.work_mode} | skills={item.skills}")
