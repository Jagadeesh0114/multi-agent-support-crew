"""Fix 2 + Fix 6: customers are really verified, and a model failure cannot crash verification."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents.music_store import memory_enabled_music_store_supervisor_with_interrupt as memory_graph
from agents.music_store import music_store_supervisor_with_interrupt as basic_graph

MODULES = [basic_graph, memory_graph]


class BrokenModel:
    """Pretends to be an AI model that always fails (like the Groq schema errors we saw)."""

    def invoke(self, *args, **kwargs):
        raise RuntimeError("model failed")


class PoliteModel:
    """Pretends to be an AI model that asks the customer to try again."""

    def invoke(self, *args, **kwargs):
        return AIMessage(content="I couldn't find that account. Please check your ID.")


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize(
    "identifier, expected",
    [
        ("5", 5),
        ("999", None),                      # does not exist: used to be accepted
        ("luisg@embraer.com.br", 1),
        ("LUISG@EMBRAER.COM.BR", 1),        # email match is case-insensitive
        ("nobody@example.com", None),
        ("+55 (12) 3923-5555", 1),
        ("x' OR '1'='1", None),             # SQL injection attempt
        ("hello", None),
    ],
)
def test_lookup_only_accepts_real_customers(module, identifier, expected):
    assert module.get_customer_id_from_identifier(identifier) == expected


@pytest.mark.parametrize("module", MODULES)
def test_real_id_is_verified_even_if_the_model_fails(module, monkeypatch):
    monkeypatch.setattr(module, "structured_llm", BrokenModel())
    result = module.verify_info({"messages": [HumanMessage(content="My customer ID is 5")]})
    assert result["customer_id"] == 5


@pytest.mark.parametrize("module", MODULES)
def test_unknown_id_is_never_reported_as_verified(module, monkeypatch):
    monkeypatch.setattr(module, "structured_llm", BrokenModel())
    monkeypatch.setattr(module, "model", PoliteModel())
    result = module.verify_info({"messages": [HumanMessage(content="My customer ID is 999")]})
    assert "customer_id" not in result
    assert "verify" not in result["messages"][0].content.lower()
