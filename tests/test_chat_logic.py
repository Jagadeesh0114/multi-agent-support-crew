"""The chat app's glue code: pausing for identity and resuming, without calling a real model."""
from langchain_core.messages import AIMessage

from agents.music_store import memory_enabled_music_store_supervisor_with_interrupt as memory_graph
from app.chat_logic import _text, build_graph, send_message


class BrokenModel:
    def invoke(self, *args, **kwargs):
        raise RuntimeError("model failed")


class PoliteModel:
    def invoke(self, *args, **kwargs):
        return AIMessage(content="I couldn't find that account. Please check your ID.")


def test_unknown_customer_pauses_and_asks_again(monkeypatch):
    monkeypatch.setattr(memory_graph, "structured_llm", BrokenModel())
    monkeypatch.setattr(memory_graph, "model", PoliteModel())
    graph = build_graph()

    result = send_message(graph, "t1", "My customer ID is 999")

    assert result["waiting_for_identity"] is True
    assert result["customer_id"] is None
    assert any("check your ID" in r for r in result["replies"])


def test_model_errors_become_a_friendly_message(monkeypatch):
    monkeypatch.setattr(memory_graph, "structured_llm", BrokenModel())

    def explode(*args, **kwargs):
        raise RuntimeError("rate limited")

    graph = build_graph()
    monkeypatch.setattr(graph, "invoke", explode)
    result = send_message(graph, "t2", "hello")
    assert result["replies"][0].startswith("Sorry, something went wrong")
    assert result["error"] == "rate limited"


def test_text_handles_content_blocks():
    assert _text(AIMessage(content=[{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}])) == "Hi there"
