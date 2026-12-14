import tiktoken

sentence = "On Sunday the museum is open from 11:00 a.m. to 5:00 p.m."
encoder = tiktoken.get_encoding("cl100k_base")
token_ids = encoder.encode(sentence)

print(sentence)
print(len(sentence), "characters", len(token_ids), "tokens")
print()

for token_id in token_ids:
    piece = encoder.decode([token_id])
    print(token_id, repr(piece))

from pathlib import Path
from google import genai

from qna_doc import config

text_path = config.DATA_DIR / "sample.txt"
text = text_path.read_text(encoding="utf-8")
characters = len(text)

print(text_path.name, characters, "characters")
print()

for encoding_name in ("cl100k_base", "o200k_base"):
    encoder = tiktoken.get_encoding(encoding_name)
    token_count = len(encoder.encode(text))
    characters_per_token = characters / token_count
    print(encoding_name, token_count, "tokens", f"{characters_per_token:.2f}", "characters per token")

client = genai.Client()
gemini_count = client.models.count_tokens(
    model=config.GEMINI_EMBEDDING_MODEL,
    contents=text,
).total_tokens
gemini_per_token = characters / gemini_count
print(
    config.GEMINI_EMBEDDING_MODEL,
    gemini_count,
    "tokens",
    f"{gemini_per_token:.2f}",
    "characters per token",
)
