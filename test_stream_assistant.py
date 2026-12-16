from types import SimpleNamespace
import stream_assistant


def test_stream_career_advice_collects_and_forwards_chunks(monkeypatch):
    seen_chunks = []

    class DummyModels:
        def generate_content_stream(self, model, contents, config):
            return iter([
                SimpleNamespace(text="Tip 1: "),
                SimpleNamespace(text="Use Pydantic schemas. "),
                SimpleNamespace(text="Tip 2: Write unit tests."),
            ])

    class DummyClient:
        def __init__(self, api_key=None):
            self.models = DummyModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(stream_assistant.genai, "Client", DummyClient)

    result = stream_assistant.stream_career_advice(
        "Give streaming tips",
        on_chunk=seen_chunks.append,
    )

    assert seen_chunks == ["Tip 1: ", "Use Pydantic schemas. ", "Tip 2: Write unit tests."]
    assert result == "Tip 1: Use Pydantic schemas. Tip 2: Write unit tests."
