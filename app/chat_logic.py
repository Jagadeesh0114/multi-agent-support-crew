"""Glue between the chat UI and the music-store agent crew.

Kept separate from the Streamlit page so it can be tested without a browser.
"""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from agents.music_store.memory_enabled_music_store_supervisor_with_interrupt import multi_agent_final

AGENT_LABELS = {
    "music_catalog_subagent": "Music agent",
    "invoice_information_subagent": "Invoice agent",
}


def build_graph():
    """Compile the crew with its own conversation memory and long-term store."""
    return multi_agent_final.compile(checkpointer=InMemorySaver(), store=InMemoryStore())


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    # Some providers return a list of content blocks
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def send_message(graph, thread_id: str, text: str) -> dict:
    """Send one customer message and return what the UI needs to show."""
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    before = len(state.values.get("messages", [])) if state.values else 0

    try:
        if state.next:
            # The crew paused to ask who the customer is: this message is the answer
            graph.invoke(Command(resume=text), config)
        else:
            graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    except Exception as e:  # e.g. a free-tier rate limit
        return {
            "replies": [f"Sorry, something went wrong on our side ({type(e).__name__}). Please try again in a minute."],
            "agents": [],
            "customer_id": state.values.get("customer_id") if state.values else None,
            "memory": state.values.get("loaded_memory", "") if state.values else "",
            "waiting_for_identity": bool(state.next),
            "error": str(e),
        }

    after = graph.get_state(config)
    new_messages = after.values.get("messages", [])[before:]
    replies = [
        _text(m) for m in new_messages
        if isinstance(m, AIMessage) and not m.tool_calls and _text(m).strip()
    ]
    agents = []
    for m in new_messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls or []:
                label = AGENT_LABELS.get(call["name"], call["name"])
                if label not in agents:
                    agents.append(label)
    return {
        "replies": replies,
        "agents": agents,
        "customer_id": after.values.get("customer_id"),
        "memory": after.values.get("loaded_memory", ""),
        "waiting_for_identity": bool(after.next),
        "error": None,
    }
