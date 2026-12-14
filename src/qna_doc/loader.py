"""Load .txt, .pdf, and .docx files from the data folder."""

import hashlib
from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from qna_doc import config

# Maps a file extension to the loader used later in this file.
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def _files_keeping_first_copy(data_dir: Path) -> tuple[list[Path], list[tuple[str, str]]]:
    candidates = []
    for path in data_dir.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        candidates.append(path)
    candidates.sort(key=lambda path: path.name.lower())

    files = []
    duplicates = []
    seen_hashes: dict[str, str] = {}
    for path in candidates:
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        original_name = seen_hashes.get(file_hash)
        if original_name is not None:
            if path.stat().st_size > 0:
                duplicates.append((path.name, original_name))
            continue
        seen_hashes[file_hash] = path.name
        files.append(path)
    return files, duplicates


def _supported_files(data_dir: Path) -> tuple[list[Path], list[str]]:
    """Return the files we keep, and a warning for each later copy."""
    files, duplicates = _files_keeping_first_copy(data_dir)
    warnings = []
    for duplicate_name, original_name in duplicates:
        warnings.append(f"Skipped duplicate of {original_name}: {duplicate_name}")
    return files, warnings


def find_file_warnings(data_dir: Path = config.DATA_DIR) -> list[str]:
    
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data folder not found: {data_dir}. "
            "Create it and add .txt, .pdf, or .docx files."
        )

    warnings: list[str] = []
    for path in sorted(data_dir.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            warnings.append(f"Skipped unsupported file: {path.name}")
        elif path.stat().st_size == 0:
            warnings.append(f"Skipped empty file: {path.name}")
    _kept, duplicate_warnings = _supported_files(data_dir)
    warnings.extend(duplicate_warnings)
    return warnings


def _load_one_file(path: Path) -> list[Document]:
    """Pick the LangChain loader that matches the file extension."""
    if path.suffix.lower() == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
    elif path.suffix.lower() == ".docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    loaded = loader.load()
    # loaded is the list of Documents from this one file, not the loader.
    search_order = []
    for cls in type(loader).__mro__:
        search_order.append(cls.__name__)
    print(path.name)
    print("  loader:", type(loader).__name__)
    print("  search order:", " -> ".join(search_order))
    for index, document in enumerate(loaded):
        preview = " ".join(document.page_content.split())[:60]
        print(f"  [{index}] characters={len(document.page_content)}")
        print(f"       metadata={document.metadata}")
        print(f"       starts: {preview}")
    return loaded


def _documents_with_text(path: Path, loaded: list[Document]) -> list[Document]:
    """Keep pages that contain text and record the file name on each one."""
    readable: list[Document] = []
    for document in loaded:
        text = (document.page_content or "").strip()
        if not text:
            continue
        # The chat screen shows this file name beside the answer.
        # Loaders often store a full path; the file name is easier to read.
        document.metadata["source"] = path.name
        document.page_content = text
        readable.append(document)
    return readable


def load_documents(data_dir: Path = config.DATA_DIR) -> tuple[list[Document], list[str]]:
    """Read the supported files in data_dir, skipping a later copy of the same bytes.

    Each returned document keeps the file name in metadata["source"].
    A PDF can return one document per page. TXT and DOCX usually return one.

    Example:
        docs, warnings = load_documents()
        docs[0].metadata["source"]  # "sample.txt"
    """
    warnings = find_file_warnings(data_dir)
    documents: list[Document] = []

    kept, _duplicate_warnings = _supported_files(data_dir)
    for path in kept:
        if path.stat().st_size == 0:
            continue

        try:
            loaded = _load_one_file(path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read '{path.name}'. "
                f"Check that it is a valid {path.suffix.lower()} file. Details: {exc}"
            ) from exc

        readable = _documents_with_text(path, loaded)
        if not readable:
            warnings.append(f"No readable text found in {path.name}")
            continue
        documents.extend(readable)

    if not documents:
        raise ValueError(
            "No readable documents were found in the data folder. "
            "Add .txt, .pdf, or .docx files that contain text."
        )
    return documents, warnings