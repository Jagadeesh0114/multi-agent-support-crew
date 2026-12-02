"""Shared test setup.

The tests never call a real AI model, so they are free, fast and work offline.
A dummy key is set only so the model object can be created when the agents are imported.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MODEL", "groq:openai/gpt-oss-120b")
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
