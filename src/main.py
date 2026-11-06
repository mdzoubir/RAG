import re
from collections import Counter

p = 'data/raw/vllm-0.10.1/docs/features/lora.md'
q = "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?"

def chunk_text(text, max_size=2000):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_size, len(text))
        chunks.append((start, end, text[start:end]))
        start = end
    return chunks

def tokenize(s):
    return re.findall(r"[a-z0-9_]+", s.lower())


text = open(p, encoding='utf-8').read()
for start, end, piece in chunk_text(text):
    print(start, end, repr(piece[:50]))