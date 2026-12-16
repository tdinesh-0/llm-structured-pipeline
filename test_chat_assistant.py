from types import SimpleNamespace
import chat_assistant


def test_send_chat_message_executes_tool_and_preserves_turns(monkeypatch):
    class FakeChat:
        def __init__(self):
            self.sent_messages = []
            self.turn = 0

        def send_message(self, message):
            self.sent_messages.append(message)
            self.turn += 1
            if self.turn == 1:
                fn_call = SimpleNamespace(name="convert_lpa_to_inr", args={"lpa": 12})
                part = SimpleNamespace(function_call=fn_call)
                content = SimpleNamespace(role="model", parts=[part])
                return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)
            return SimpleNamespace(candidates=[], text="12 LPA equals 1,200,000 INR.")

    fake_chat = FakeChat()

    class DummyChats:
        def create(self, model, config):
            return fake_chat

    class DummyClient:
        def __init__(self, api_key=None):
            self.chats = DummyChats()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(chat_assistant.genai, "Client", DummyClient)

    chat = chat_assistant.create_career_chat()
    reply = chat_assistant.send_chat_message(chat, "Convert 12 LPA to INR")

    assert "1,200,000" in reply
    assert len(fake_chat.sent_messages) == 2
