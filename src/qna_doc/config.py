"""Project configuration for the installed qna_doc package.

This module lives inside the package so uv-installed commands and Streamlit
entry points do not depend on the process working directory.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config" / "config.json"

load_dotenv(PROJECT_ROOT / ".env")

TEXT_SETTINGS = (
    "llm_provider",
    "openai_chat_model",
    "openai_embedding_model",
    "gemini_chat_model",
    "gemini_embedding_model",
)
NUMBER_SETTINGS = ("chunk_size", "chunk_overlap", "retriever_k")


def load_settings(path: Path = CONFIG_FILE) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Settings file not found: {path}. "
            "Create config/config.json in the project folder."
        )

    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"config/config.json is not valid JSON (line {exc.lineno}, "
            f"column {exc.colno}). Check for a missing comma or quote."
        ) from exc

    if not isinstance(settings, dict):
        raise ValueError("config/config.json must contain one JSON object.")

    allowed = TEXT_SETTINGS + NUMBER_SETTINGS
    for name in settings:
        if name not in allowed:
            raise ValueError(
                f"Unknown setting '{name}' in config/config.json. "
                f"Allowed settings: {', '.join(allowed)}."
            )

    for name in allowed:
        if name not in settings:
            raise ValueError(f"config/config.json is missing the setting '{name}'.")

    for name in TEXT_SETTINGS:
        value = settings[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"'{name}' in config/config.json must be a non-empty string."
            )

    for name in NUMBER_SETTINGS:
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"'{name}' in config/config.json must be a whole number."
            )

    return settings


_settings = load_settings()

LLM_PROVIDER = _settings["llm_provider"]
OPENAI_CHAT_MODEL = _settings["openai_chat_model"]
OPENAI_EMBEDDING_MODEL = _settings["openai_embedding_model"]
GEMINI_CHAT_MODEL = _settings["gemini_chat_model"]
GEMINI_EMBEDDING_MODEL = _settings["gemini_embedding_model"]
CHUNK_SIZE = _settings["chunk_size"]
CHUNK_OVERLAP = _settings["chunk_overlap"]
RETRIEVER_K = _settings["retriever_k"]

DATA_DIR = PROJECT_ROOT / "data"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"


def provider_name() -> str:
    name = str(LLM_PROVIDER).strip().lower()
    if name not in ("openai", "gemini"):
        raise ValueError(
            f"Unsupported provider '{LLM_PROVIDER}'. "
            "Set llm_provider in config/config.json to 'openai' or 'gemini'."
        )
    return name


def chat_model_name() -> str:
    return OPENAI_CHAT_MODEL if provider_name() == "openai" else GEMINI_CHAT_MODEL


def embedding_model_name() -> str:
    return (
        OPENAI_EMBEDDING_MODEL
        if provider_name() == "openai"
        else GEMINI_EMBEDDING_MODEL
    )


def require_api_key() -> None:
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
