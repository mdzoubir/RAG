import re
from collections import Counter

p = 'data/raw/vllm-0.10.1/docs/features/lora.md'
q = "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?"


def tokenize(s):
    return re.findall("[a-z0-9_]+", s.lower())


text = open(p, encoding='utf-8').read()
for start, end, piece in chunk_text(text):
    print(start, end, repr(piece[:50]))
