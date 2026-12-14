# QnA_Doc

QnA_Doc is a local-document RAG application. It accepts `.txt`, `.pdf`, and
`.docx` files, builds a FAISS search index, retrieves relevant passages, and
asks an OpenAI or Gemini chat model to answer strictly from that retrieved
context.

The existing `HERITAGE & INNOVATION MUSEUM` sample data is for demonstration.
The application can be pointed at other documents by replacing or adding files
in `data/`.


# Running Project Videos:
<div style="width:80%">
  <img src="./images/RunProject-c1.gif" />
</div>


# Running Project Test Cases by file:
<div style="width:80%">
  <img src="./images/TestCase-c2.gif.gif" />
</div>


## Architecture

```text
User
  |
  v
Streamlit UI (src/qna_doc/main.py)
  |
  +--> Document discovery/loading (loader.py)
  |      .txt  -> TextLoader
  |      .pdf  -> PyPDFLoader
  |      .docx -> Docx2txtLoader
  |
  +--> Recursive text splitting (splitter.py)
  |
  +--> Embedding provider (embeddings.py)
  |      OpenAI or Gemini
  |
  +--> FAISS vector index (vector_store.py)
  |      data fingerprint + manifest determine cache validity
  |
  +--> Similarity retrieval (retriever.py)
  |
  +--> Grounded prompt (main.py)
  |
  +--> Chat provider (llm_client.py)
  |
  v
Answer + source file names
```

Configuration and secrets are intentionally separate:

- `config/config.json` contains provider names, model names, chunk settings,
  and retriever settings.
- `.env` contains `OPENAI_API_KEY` or `GEMINI_API_KEY`.
- `src/qna_doc/config.py` exposes validated settings to the installed package.
- `config.py` remains as a compatibility entry point for existing root-level
  scripts and quick checks.
- `data/` contains source documents.
- `vector_store/` contains the generated FAISS index and cache manifest.

## Single-line flow

`Files -> loader -> documents -> recursive chunks -> embeddings -> FAISS -> top-k retrieval -> grounded prompt -> chat model -> answer + sources`

On each request, the app first creates or reuses a FAISS index, retrieves the
configured number of passages, sends those passages plus the question to the
selected chat model, and displays source file names when available.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An API key for the provider selected in `config/config.json`

## Setup

```powershell
uv sync
Copy-Item .env.example .env
```

Set one key in `.env`:

```dotenv
OPENAI_API_KEY=your-key
# or
GEMINI_API_KEY=your-key
```

Then choose the provider and models in `config/config.json`. Valid provider
values are `openai` and `gemini`.

## Run with uv

The recommended package entry point does not require `PYTHONPATH`:

```powershell
uv run qna-doc
```

Or run Streamlit directly:

```powershell
uv run python -m streamlit run src\qna_doc\main.py --server.port 8921
```

Open `http://localhost:8921`.

The package entry and direct command work without changing the process
directory or exposing `config.py` as a top-level module.

## Usage

1. Add `.txt`, `.pdf`, or `.docx` files to `data/`.
2. Start the app.
3. Ask about information contained in those files.
4. Review the answer and source file names displayed below it.
5. Use **Rebuild index** after changing files, providers, or chunk settings.

The app does not answer from outside the retrieved context. If no relevant
passages are found, or the context is insufficient, it reports that it cannot
answer from the documents.

## Configuration methods

| Method | Significance |
|---|---|
| `load_settings(path)` | Reads `config/config.json` and validates provider, model, and numeric settings. |
| `provider_name()` | Normalizes and validates `llm_provider`. |
| `chat_model_name()` | Returns the configured chat model for the selected provider. |
| `embedding_model_name()` | Returns the configured embedding model for the selected provider. |
| `require_api_key()` | Fails early with a clear message when the selected provider key is missing. |

## Module methods

| Module | Method | Significance |
|---|---|---|
| `loader.py` | `find_file_warnings()` | Checks missing folders, unsupported files, empty files, and duplicate copies. |
| `loader.py` | `load_documents()` | Loads supported files and adds a source file name to each LangChain document. |
| `loader.py` | `_load_one_file()` | Selects the loader appropriate for `.txt`, `.pdf`, or `.docx`. |
| `splitter.py` | `split_documents()` | Uses recursive character splitting to create overlapping retrieval chunks. |
| `embeddings.py` | `get_embeddings()` | Creates the OpenAI or Gemini embedding client. |
| `vector_store.py` | `make_fingerprint()` | Detects provider, model, chunk, and source-file changes. |
| `vector_store.py` | `save_index()` | Builds and persists the FAISS index plus a cache manifest. |
| `vector_store.py` | `load_index()` | Reuses a valid index or rebuilds when its fingerprint changed. |
| `vector_store.py` | `clear_index()` | Removes generated FAISS and manifest files. |
| `retriever.py` | `retrieve()` | Performs top-`k` similarity search for a validated question. |
| `llm_client.py` | `get_chat_model()` | Creates the configured chat model with deterministic temperature `0`. |
| `llm_client.py` | `read_model_text()` | Normalizes text returned by OpenAI or Gemini message objects. |
| `main.py` | `build_prompt()` | Builds the source-grounded prompt and explicit no-invention instruction. |
| `main.py` | `answer_question()` | Retrieves passages, calls the chat model, and collects source names. |
| `main.py` | `load_or_build_index()` | Caches index loading/building for the Streamlit session. |
| `main.py` | `main()` | Runs the Streamlit chat interface and rebuild action. |
| `__init__.py` | `main()` | Console entry point that launches the Streamlit app through uv. |

## Demo and test files

The demos are educational checks and use package imports. Run them from the
project root through uv:

```powershell
uv run python src\qna_doc\TestCases\demo_tokens.py
uv run python src\qna_doc\TestCases\demo_fixed_vs_recursive.py
uv run python src\qna_doc\TestCases\demo_chunks.py
```

| Demo | Purpose |
|---|---|
| `demo_tokens.py` | Compares character and provider token counts for the sample text. |
| `demo_fixed_vs_recursive.py` | Compares fixed-size splitting with recursive, separator-aware splitting. |
| `demo_chunks.py` | Prints generated chunk metadata, character counts, and token counts. |

`demo_tokens.py` needs a provider API key because it requests Gemini token
counting. The other demos do not require a model request, but `uv` still needs
the project dependencies synchronized.

## Quick checks

```powershell
uv run python -c "from qna_doc import config; print(config.LLM_PROVIDER); print(config.chat_model_name()); print(config.embedding_model_name())"
uv run python -c "from qna_doc import __version__; print(__version__)"
uv run python -c "from qna_doc.loader import load_documents; docs, warnings = load_documents(); print(len(docs), warnings)"
```
