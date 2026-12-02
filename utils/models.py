"""
Model configuration.

MODEL picks the main AI model and FALLBACK_MODEL (optional) a backup, both from .env.
Examples:  MODEL="groq:qwen/qwen3.8-27b"   FALLBACK_MODEL="google_genai:gemini-2.5-flash"
"""
import os
import time

from dotenv import load_dotenv

load_dotenv(override=True)
from langchain.chat_models import init_chat_model  # noqa: E402

MODEL_NAME = os.getenv("MODEL", "groq:openai/gpt-oss-120b")
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL", "").strip()

model = init_chat_model(MODEL_NAME)
fallback_model = init_chat_model(FALLBACK_MODEL_NAME) if FALLBACK_MODEL_NAME else None


def resilience_middleware():
    """For agents built with create_agent: retry a failed model call, then switch to the backup model."""
    from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware

    middleware = []
    if fallback_model is not None:
        middleware.append(ModelFallbackMiddleware(fallback_model))
    middleware.append(ModelRetryMiddleware(max_retries=2, on_failure="error", initial_delay=1.0))
    return middleware


def invoke_with_resilience(primary, backup, messages, retries=2, delay=1.0):
    """For hand-built nodes: same idea - retry the main model, then try the backup."""
    last_error = None
    for attempt in range(retries + 1):
        try:
            return primary.invoke(messages)
        except Exception as e:  # e.g. Groq "tool call validation failed"
            last_error = e
            if attempt < retries:
                time.sleep(delay * (2 ** attempt))
    if backup is not None:
        return backup.invoke(messages)
    raise last_error
