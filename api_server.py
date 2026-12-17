import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from schemas import JobPosting
from vector_store import DEFAULT_STORE_PATH, query_index

load_dotenv()

MODEL_ID = "gemini-3.8-flash"
app = FastAPI(title="AI Extraction & RAG Search API", version="1.0.0")


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=5, description="Raw job posting or text to extract.")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Semantic search query.")
    top_k: int = Field(default=3, ge=1, le=10)
    store_path: str = Field(default_factory=lambda: os.getenv("STORE_PATH", str(DEFAULT_STORE_PATH)))


def extract_job_from_text(raw_text: str) -> JobPosting:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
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


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/extract", response_model=JobPosting)
def extract_endpoint(payload: ExtractRequest) -> JobPosting:
    try:
        return extract_job_from_text(payload.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/search")
def search_endpoint(payload: SearchRequest) -> dict:
    store_file = Path(payload.store_path)
    if not store_file.exists():
        raise HTTPException(status_code=404, detail=f"Vector store not found: {store_file}")

    try:
        matches = query_index(payload.query, store_path=store_file, top_k=payload.top_k)
        return {"query": payload.query, "results": matches}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
