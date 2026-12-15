import asyncio
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from schemas import JobPosting

print("1. Loading .env...", flush=True)
load_dotenv()
MODEL_ID = "gemini-3.8-flash"


async def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    print("2. Sending 1 request...", flush=True)
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=15000))
    t0 = time.perf_counter()
    resp = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL_ID,
        contents="Extract job: Python AI Engineer, remote, 2 yrs, Python, FastAPI, 12 LPA INR.",
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=JobPosting,
        ),
    )
    print(f"3. Done in {time.perf_counter() - t0:.2f}s", flush=True)
    print(JobPosting.model_validate_json(resp.text or "{}").model_dump_json(indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
