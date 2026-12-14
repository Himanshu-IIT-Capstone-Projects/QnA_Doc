"""Settings for the basic RAG chatbot.

Edit config.json to switch providers or adjust chunking. This file reads
config.json once when the app starts, so restart Streamlit after an edit.
API keys stay in .env and are never written to this file.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file. Paths below stay correct no matter
# which directory the terminal was in when the app started.
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_ROOT / "config/config.json"

# Load .env from the project root before any code reads API keys.
load_dotenv(PROJECT_ROOT / ".env")

# Every setting config.json may contain, and the type its value must have.
TEXT_SETTINGS = (
    "llm_provider",
    "openai_chat_model",
    "openai_embedding_model",
    "gemini_chat_model",
    "gemini_embedding_model",
)
NUMBER_SETTINGS = ("chunk_size", "chunk_overlap", "retriever_k")


def load_settings(path: Path = CONFIG_FILE) -> dict:
    """Read config.json and check that every setting is present and valid.

    Example:
        load_settings()["chunk_size"]  # 500
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Settings file not found: {path}. "
            "Create config.json in the project folder."
        )

    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"config.json is not valid JSON (line {exc.lineno}, column {exc.colno}). "
            "Check for a missing comma or quote."
        ) from exc

    if not isinstance(settings, dict):
        raise ValueError("config.json must contain one JSON object inside { }.")

    allowed = TEXT_SETTINGS + NUMBER_SETTINGS
    for name in settings:
        if name not in allowed:
            raise ValueError(
                f"Unknown setting '{name}' in config.json. "
                f"Allowed settings: {', '.join(allowed)}."
            )

    for name in allowed:
        if name not in settings:
            raise ValueError(f"config.json is missing the setting '{name}'.")

    for name in TEXT_SETTINGS:
        if not isinstance(settings[name], str) or not settings[name].strip():
            raise ValueError(f"'{name}' in config.json must be a non-empty text value in quotes.")

    for name in NUMBER_SETTINGS:
        value = settings[name]
        # bool is a kind of int in Python, so true/false would pass the int check.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"'{name}' in config.json must be a whole number without quotes.")

    return settings


_settings = load_settings()

# "openai" or "gemini". The loader, splitter, index, and chat UI stay the same.
LLM_PROVIDER = _settings["llm_provider"]

# Chat models write the answer. Embedding models turn text into numbers.
# They are different models and are not interchangeable.
# OpenAI plans to retire gpt-4o-mini on January 14, 2027.
# Replace that name in config.json if the date has passed.
OPENAI_CHAT_MODEL = _settings["openai_chat_model"]
OPENAI_EMBEDDING_MODEL = _settings["openai_embedding_model"]

GEMINI_CHAT_MODEL = _settings["gemini_chat_model"]
GEMINI_EMBEDDING_MODEL = _settings["gemini_embedding_model"]

# A chunk is one piece of a document stored in the search index.
# chunk_size is the maximum number of characters in a piece.
# chunk_overlap repeats a few characters at the edge of the next piece
# so a sentence that lands on a boundary is not lost.
# Example: chunk_size 500 and chunk_overlap 80 means the next piece
# starts 420 characters after the previous piece started.
CHUNK_SIZE = _settings["chunk_size"]
CHUNK_OVERLAP = _settings["chunk_overlap"]

# How many matching pieces to send to the chat model for one question.
RETRIEVER_K = _settings["retriever_k"]

DATA_DIR = PROJECT_ROOT / "data"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"


def provider_name() -> str:
    """Return the selected provider, or raise a clear error."""
    name = str(LLM_PROVIDER).strip().lower()
    if name not in ("openai", "gemini"):
        raise ValueError(
            f"Unsupported provider '{LLM_PROVIDER}'. "
            "Set llm_provider in config.json to 'openai' or 'gemini'."
        )
    return name


def chat_model_name() -> str:
    """Return the chat model that matches the selected provider."""
    if provider_name() == "openai":
        return OPENAI_CHAT_MODEL
    return GEMINI_CHAT_MODEL


def embedding_model_name() -> str:
    """Return the embedding model that matches the selected provider."""
    if provider_name() == "openai":
        return OPENAI_EMBEDDING_MODEL
    return GEMINI_EMBEDDING_MODEL


def require_api_key() -> None:
    """Stop early when the selected provider has no API key.

    The LangChain classes read the key from the environment themselves.
    This check only makes the missing-key message easier to understand.
    """
    provider = provider_name()
    if provider == "openai":
        if os.getenv("OPENAI_API_KEY", "").strip():
            return
        raise RuntimeError(
            "Missing OpenAI API key. Copy .env.example to .env, "
            "set OPENAI_API_KEY, and restart the app."
        )

    if os.getenv("GEMINI_API_KEY", "").strip():
        return
    raise RuntimeError(
        "Missing Gemini API key. Copy .env.example to .env, "
        "set GEMINI_API_KEY, and restart the app."
    )