"""Fix 6: saving memory can never crash the conversation."""
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from agents.music_store import memory_enabled_music_store_supervisor_with_interrupt as memory_graph


class FailingStructuredModel:
    def with_structured_output(self, schema):
        return self

    def invoke(self, *args, **kwargs):
        raise RuntimeError("tool call validation failed: missing properties: 'music_preferences'")


def state():
    return {"customer_id": 5, "loaded_memory": "", "messages": [HumanMessage(content="My customer ID is 5")]}


def test_memory_failure_does_not_crash(monkeypatch):
    monkeypatch.setattr(memory_graph, "model", FailingStructuredModel())
    store = InMemoryStore()
    assert memory_graph.create_memory(state(), store) == {}
    assert store.get(("memory_profile", "5"), "user_memory") is None


def test_profile_without_preferences_is_valid():
    """Before the fix, an empty profile was rejected and crashed the run."""
    profile = memory_graph.UserProfile()
    assert profile.music_preferences == []


def test_loaded_memory_is_formatted():
    text = memory_graph.format_user_memory({"memory": {"music_preferences": ["AC/DC", "Guns N' Roses"]}})
    assert text == "Music Preferences: AC/DC, Guns N' Roses"
