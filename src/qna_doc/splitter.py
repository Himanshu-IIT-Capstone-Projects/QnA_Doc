"""Split loaded documents into smaller chunks before embedding."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qna_doc import config


def split_documents(
    documents: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:

    if chunk_size <= 0:
        raise ValueError("chunk_size in config.json must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap in config.json must be 0 or more, and smaller than chunk_size."
        )
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    # split_documents copies metadata onto every chunk automatically.
    return splitter.split_documents(documents)