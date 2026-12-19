from collections import Counter
import os
import re
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from src.chunker import chunk_text
from src.models import BM25Index, MinimalSource

WORD_REGEX = r"[A-Za-z0-9]+"
PART_REGEX = r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+"


def list_files(directory_name: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(directory_name):
        for filename in files:
            if filename.endswith((".md", ".py", ".txt")):
                paths.append(os.path.join(root, filename))
    return paths


# def read_file(file_path: str) -> Optional[str]:
#     try:
#         with open(file_path, 'r', encoding="utf-8") as f:
#             return f.read()
#     except Exception:
#         return None


def build_corpus(
        root: str, max_size: int = 2000
        ) -> List[Tuple[MinimalSource, str]]:
    files = list_files(root)
    chunks = []
    for file in tqdm(files, desc="Chunking", unit=" file"):
        try:
            with open(file, 'r', encoding="utf-8") as f:
                text = f.read()
        except Exception:
            continue
        chunks += chunk_text(file, text, max_size)
    return chunks


def tokenizer(text: str) -> List[str]:
    tokens = []
    words = re.findall(WORD_REGEX, text)

    for word in words:
        whole = word.lower()
        tokens.append(whole)
        parts = re.findall(PART_REGEX, word)
        for p in parts:
            pl = p.lower()
            if pl != whole:
                tokens.append(pl)
    return tokens


def build_index(root: str, max_size: int = 2000
                ) -> BM25Index:
    chunks = build_corpus(root, max_size)
    sources: List[MinimalSource] = []
    doc_len = []
    postings: Dict = {}
    for chunk_id, (source, text) in tqdm(
            enumerate(chunks),
            total=len(chunks),
            desc="Tokenizing",
            unit=" chunk"
    ):
        tokens = tokenizer(text)
        sources.append(source)
        doc_len.append(len(tokens))
        freqs = Counter(tokens)
        for term, freq in freqs.items():
            postings.setdefault(term, []).append((chunk_id, freq))
    n_chunks = len(sources)
    avgdl = sum(doc_len) / n_chunks if n_chunks != 0 else 1
    return BM25Index(
        sources=sources,
        doc_len=doc_len,
        postings=postings,
        n_chunks=n_chunks,
        avgdl=avgdl
    )


def save_index(index: BM25Index, out_dir: str = "data/processed") -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "chunks.json")
    with open(path, 'w', encoding="utf-8") as f:
        f.write(index.model_dump_json())
    return path


def load_index(out_dir: str = "data/processed") -> Optional[BM25Index]:
    path = os.path.join(out_dir, "chunks.json")
    try:
        with open(path, 'r', encoding="utf-8") as f:
            data = f.read()
        return BM25Index.model_validate_json(data)
    except Exception:
        return None
