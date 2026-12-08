import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load API key from .env file
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found! Check your .env file.")

# 2. Initialize official Google GenAI client
client = genai.Client()

# Approximate USD pricing per 1 Million tokens (Freelancing client cost estimation)
MODEL_PRICING_PER_1M = {
    "gemini-3.8-flash": {"input": 0.15, "output": 0.60},
    "gemini-3.8-pro": {"input": 1.25, "output": 10.00},
}

CSV_FILE = Path("benchmark_results.csv")
CSV_HEADERS = [
    "timestamp_utc",
    "model",
    "temperature",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "response_preview",
]


def estimate_cost(model: str, in_tok: int, out_tok: int, think_tok: int) -> float:
    rates = MODEL_PRICING_PER_1M.get(model, {"input": 0.0, "output": 0.0})
    billable_out = out_tok + think_tok
    cost = (in_tok / 1_000_000) * rates["input"] + (billable_out / 1_000_000) * rates["output"]
    return round(cost, 8)


def save_to_csv(row: dict) -> None:
    file_exists = CSV_FILE.exists()
    with CSV_FILE.open(mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_test(model: str, system_prompt: str, user_prompt: str, temp: float) -> dict:
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temp,
        max_output_tokens=300,
    )

    start_time = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=config,
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    usage = response.usage_metadata
    in_tok = usage.prompt_token_count or 0
    out_tok = usage.candidates_token_count or 0
    think_tok = getattr(usage, "thoughts_token_count", 0) or 0
    tot_tok = usage.total_token_count or 0

    preview = (response.text or "").replace("\n", " ").strip()[:100]

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "temperature": temp,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "total_tokens": tot_tok,
        "estimated_cost_usd": estimate_cost(model, in_tok, out_tok, think_tok),
        "response_preview": preview,
    }
    save_to_csv(record)
    return record


def main() -> None:
    system_prompt = (
        "You are an AI automation consultant. "
        "Explain technical concepts concisely for business clients."
    )
    user_prompt = (
        "Explain how an AI customer support agent reduces manual workload "
        "for a real estate agency in 3 bullet points."
    )

    models = ["gemini-3.8-flash", "gemini-3.8-pro"]
    temperatures = [0.0, 0.7, 1.2]

    print(f"{'MODEL':<18} | {'TEMP':<4} | {'LATENCY':<10} | {'IN/OUT/THINK':<14} | {'COST ($)'}")
    print("-" * 72)

    for model in models:
        for temp in temperatures:
            try:
                res = run_test(model, system_prompt, user_prompt, temp)
                tok_str = f"{res['input_tokens']}/{res['output_tokens']}/{res['thinking_tokens']}"
                print(
                    f"{res['model']:<18} | "
                    f"{res['temperature']:<4} | "
                    f"{res['latency_ms']:>7.1f} ms | "
                    f"{tok_str:<14} | "
                    f"${res['estimated_cost_usd']:.6f}"
                )
            except Exception as e:
                print(f"{model:<18} | {temp:<4} | ERROR: {e}")

    print(f"\nDone! Results saved to: {CSV_FILE.resolve()}")


if __name__ == "__main__":
    main()