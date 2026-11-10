import os
import re
from typing import List, Optional, Tuple
from tqdm import tqdm

from src.chunker import chunk_text
from src.models import MinimalSource


def list_files(directory_name: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(directory_name):
        for filename in files:
            if filename.endswith((".md", ".py", ".txt")):
                paths.append(os.path.join(root, filename))
    return paths


def read_file(file_path: str) -> Optional[str]:
    try:
        with open(file_path, 'r', encoding="utf-8") as f:
            return f.read()
    except Exception:
        return None


def build_corpus(
        root: str, max_size: int = 2000
        ) -> List[Tuple[MinimalSource, str]]:
    files = list_files(root)
    chunks = []
    for file in tqdm(files, desc="indexing"):
        text = read_file(file)
        if text is None:
            continue
        chunks += chunk_text(file, text, max_size)
    return chunks


def tokenizer(text: str) -> List[str]:
    tokens = []
    for word in re.findall(r'[A-Za-z0-9]+', text):
        whole = word.lower()
        tokens.append(whole)
        parts = re.findall(r'[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+', word)
        for p in parts:
            pl = p.lower()
            if pl != whole:
                tokens.append(pl)
    return tokens
