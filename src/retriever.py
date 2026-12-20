from collections import defaultdict
from typing import Dict, List, Set
import math

from src.indexer import tokenizer
from src.models import BM25Index, MinimalSource


def retrieve(index: BM25Index, query: str,
             top_k: int = 5,
             k1: float = 1.5, b: float = 0.75
             ) -> List[MinimalSource]:
    query_tokens = set(tokenizer(query))
    scores = bm25_scores(index, query_tokens, k1, b)
    sorted_scores = sorted(
        scores.items(), key=lambda i: i[1], reverse=True)[:top_k]

    return [index.sources[chunk_id]
            for chunk_id, _ in sorted_scores]


def bm25_scores(
        index: BM25Index,
        query_tokens: Set[str],
        k1: float,
        b: float
        ) -> Dict[int, float]:
    scores: Dict[int, float] = defaultdict(float)
    N = index.n_chunks
    avgdl = index.avgdl
    terms = index.term_freqs
    if N == 0 or avgdl == 0:
        return scores
    for token in query_tokens:
        if token not in terms:
            continue
        df = len(terms[token])
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for chunk_id, tf in terms[token]:
            dl = index.doc_lens[chunk_id]
            length_penalty = 1 - b + b * (dl / avgdl)
            tf_score = (tf * (k1 + 1)) / (tf + k1 * length_penalty)
            scores[chunk_id] += idf * tf_score

    return scores
