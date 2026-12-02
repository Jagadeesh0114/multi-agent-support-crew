"""Add F: a failing model call is retried, then handed to the backup model."""
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from utils.models import invoke_with_resilience


class ScriptedModel(BaseChatModel):
    """A fake chat model: fails a set number of times, then answers."""

    reply: str = "ok"
    failures: int = 0
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("tool call validation failed")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def test_retry_recovers_from_one_bad_response():
    primary = ScriptedModel(reply="from main model", failures=1)
    result = invoke_with_resilience(primary, None, [HumanMessage("hi")], delay=0)
    assert result.content == "from main model"
    assert primary.calls == 2


def test_backup_model_used_when_main_keeps_failing():
    primary = ScriptedModel(failures=99)
    backup = ScriptedModel(reply="from backup model")
    result = invoke_with_resilience(primary, backup, [HumanMessage("hi")], retries=2, delay=0)
    assert result.content == "from backup model"
    assert primary.calls == 3


def test_error_raised_when_no_backup_and_main_keeps_failing():
    with pytest.raises(RuntimeError):
        invoke_with_resilience(ScriptedModel(failures=99), None, [HumanMessage("hi")], retries=1, delay=0)


def test_agent_middleware_switches_to_backup():
    """Same behaviour for the supervisor and invoice agent, which use create_agent middleware."""
    agent = create_agent(
        ScriptedModel(failures=99),
        tools=[],
        middleware=[
            ModelFallbackMiddleware(ScriptedModel(reply="answered by backup")),
            ModelRetryMiddleware(max_retries=1, on_failure="error", initial_delay=0.01),
        ],
    )
    result = agent.invoke({"messages": [HumanMessage("hi")]})
    assert result["messages"][-1].content == "answered by backup"
