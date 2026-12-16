import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError

load_dotenv()

MODEL_ID = "gemini-3.8-flash"


def stream_career_advice(prompt: str, retries: int = 2, on_chunk=None) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=0.2,
        system_instruction=(
            "You are a practical AI engineering and career mentor. Give clear, concise, "
            "actionable answers with short bullet points when helpful."
        ),
    )

    for attempt in range(1, retries + 1):
        chunks: list[str] = []
        try:
            for chunk in client.models.generate_content_stream(
                model=MODEL_ID,
                contents=prompt,
                config=config,
            ):
                piece = getattr(chunk, "text", None) or ""
                if piece:
                    chunks.append(piece)
                    if on_chunk:
                        on_chunk(piece)
            return "".join(chunks)
        except (ServerError, APIError) as exc:
            status_code = getattr(exc, "code", None)
            is_retryable = isinstance(exc, ServerError) or status_code in (429, 500, 502, 503, 504)
            if not is_retryable or attempt == retries:
                raise


if __name__ == "__main__":
    question = (
        "Give 4 practical tips for a BTech CSE AI/ML student building freelance "
        "Python + Gemini API automation projects."
    )
    print("--- Streaming Response ---\n", flush=True)
    full_text = stream_career_advice(
        question,
        on_chunk=lambda part: print(part, end="", flush=True),
    )
    print(f"\n\n--- Done ({len(full_text)} chars) ---", flush=True)
