import json
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_ID = "gemini-3.8-flash"


def convert_lpa_to_inr(lpa: float) -> int:
    """Convert salary in Lakhs Per Annum (LPA) to exact INR per year."""
    return int(round(lpa * 100000))


def calculate_monthly_take_home_estimate(annual_inr: int, tax_and_deduction_pct: float = 20.0) -> dict:
    """Estimate monthly net pay in INR after a flat tax/deduction percentage."""
    net_annual = annual_inr * (1.0 - tax_and_deduction_pct / 100.0)
    monthly_net = round(net_annual / 12.0, 2)
    return {
        "annual_gross_inr": annual_inr,
        "deduction_pct": tax_and_deduction_pct,
        "estimated_monthly_net_inr": monthly_net,
    }


TOOLS_MAP = {
    "convert_lpa_to_inr": convert_lpa_to_inr,
    "calculate_monthly_take_home_estimate": calculate_monthly_take_home_estimate,
}


def run_tool_agent(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=0.0,
        tools=[convert_lpa_to_inr, calculate_monthly_take_home_estimate],
        system_instruction=(
            "You are a salary assistant. Always use the provided tools for LPA-to-INR "
            "conversion and monthly take-home estimation instead of doing mental math."
        ),
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    for _ in range(5):
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0] if response.candidates else None
        parts = candidate.content.parts if (candidate and candidate.content and candidate.content.parts) else []
        function_calls = [p.function_call for p in parts if getattr(p, "function_call", None)]

        if not function_calls:
            return response.text or ""

        if candidate and candidate.content:
            contents.append(candidate.content)

        tool_response_parts: list[types.Part] = []
        for fn_call in function_calls:
            fn_name = fn_call.name or ""
            fn_args = dict(fn_call.args or {})
            print(f"[Tool Call] {fn_name}({fn_args})", flush=True)

            fn = TOOLS_MAP.get(fn_name)
            if fn is None:
                payload = {"error": f"Unknown tool: {fn_name}"}
            else:
                try:
                    result = fn(**fn_args)
                    payload = result if isinstance(result, dict) else {"result": result}
                except Exception as exc:
                    payload = {"error": str(exc)}

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=payload,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    return "Max tool iterations reached."


if __name__ == "__main__":
    user_query = (
        "An offer is 18 LPA. Convert it to INR and estimate monthly take-home "
        "assuming 20% deductions, then give a short summary."
    )
    answer = run_tool_agent(user_query)
    print("\n--- Final Answer ---", flush=True)
    print(answer, flush=True)
