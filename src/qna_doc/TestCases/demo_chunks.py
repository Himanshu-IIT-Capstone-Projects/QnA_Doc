import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from qna_doc.loader import load_documents
from qna_doc.splitter import split_documents

import tiktoken

# Try 100 to see position 13 move into the Word file. config.json is not changed.
chunk_size = 500

enc = tiktoken.get_encoding("cl100k_base")
docs, _ = load_documents()
chunks = split_documents(docs, chunk_size=chunk_size)

print("chunks", len(chunks))
for i, c in enumerate(chunks):
    preview = " ".join(c.page_content.split())[:60]
    print(
        i,
        c.metadata["source"],
        len(c.page_content),
        "characters",
        len(enc.encode(c.page_content)),
        "tokens",
        c.metadata,
        preview,
    )

print()
print("chunk 13:")
print(chunks[13].page_content)
