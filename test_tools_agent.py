from types import SimpleNamespace
import tools_agent


def test_convert_and_estimate_tools():
    inr = tools_agent.convert_lpa_to_inr(12.5)
    assert inr == 1250000

    est = tools_agent.calculate_monthly_take_home_estimate(1200000, 20.0)
    assert est["estimated_monthly_net_inr"] == 80000.0


def test_run_tool_agent_executes_function_call(monkeypatch):
    call_count = {"n": 0}

    fn_call_obj = SimpleNamespace(
        name="convert_lpa_to_inr",
        args={"lpa": 10},
    )
    part_with_fn = SimpleNamespace(function_call=fn_call_obj)
    part_with_text = SimpleNamespace(text="10 LPA is 1,000,000 INR.")

    class DummyModels:
        def generate_content(self, model, contents, config):
            call_count["n"] += 1
            if call_count["n"] == 1:
                content = SimpleNamespace(role="model", parts=[part_with_fn])
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=content)],
                    text=None,
                )
            content = SimpleNamespace(role="model", parts=[part_with_text])
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=content)],
                text="10 LPA is 1,000,000 INR.",
            )

    class DummyClient:
        def __init__(self, api_key=None):
            self.models = DummyModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(tools_agent.genai, "Client", DummyClient)

    out = tools_agent.run_tool_agent("Convert 10 LPA to INR")
    assert "1,000,000" in out
    assert call_count["n"] == 2
