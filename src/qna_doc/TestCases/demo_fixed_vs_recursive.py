import tiktoken
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from qna_doc.loader import load_documents

docs, _ = load_documents()
text = docs[-1].page_content

fixed = CharacterTextSplitter(separator="", chunk_size=200, chunk_overlap=0).split_text(text)
smart = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0).split_text(text)

print("FIXED", len(fixed))
for i, c in enumerate(fixed):
    print(i, len(c), repr(c[:20]), "...", repr(c[-20:]))

print("RECURSIVE", len(smart))
for i, c in enumerate(smart):
    print(i, len(c), repr(c[:20]), "...", repr(c[-20:]))

# 120 is an example ceiling, about 500 characters of ordinary English.
# It is not calculated from the number of tokens in this file.
encoder = tiktoken.get_encoding("cl100k_base")
token_chunks = RecursiveCharacterTextSplitter(
    chunk_size=120,
    chunk_overlap=0,
    length_function=lambda text: len(encoder.encode(text)),
).split_text(text)

print("RECURSIVE TOKENS", len(token_chunks), "example ceiling 120")
for i, c in enumerate(token_chunks):
    print(
        i,
        len(encoder.encode(c)),
        "tokens",
        len(c),
        "characters",
        repr(c[:20]),
        "...",
        repr(c[-20:]),
    )
