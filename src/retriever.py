from typing import Dict, List, Set, Tuple
import math

from src.indexer import tokenizer
from src.models import BM25Index, MinimalSource


def retrieve(index: BM25Index, query: str,
             top_k: int = 5,
             k1: float = 1.5, b: float = 0.75
             ) -> List[Tuple[MinimalSource, float]]:
    query_tokens = set(tokenizer(query))
    scores = bm25_scores(index, query_tokens, k1, b)
    sorted_scores = sorted(
        scores.items(), key=lambda i: i[1], reverse=True)[:top_k]
    return [(index.sources[chunk_id], score)
            for chunk_id, score in sorted_scores]


def bm25_scores(
        index: BM25Index,
        query_tokens: Set[str],
        k1: float = 1.5,
        b: float = 0.75
        ) -> Dict[int, float]:
    scores: Dict = {}
    n = index.n_chunks
    avgdl = index.avgdl
    for token in query_tokens:
        posting = index.postings.get(token)
        if posting is None:
            continue
        df = len(posting)  # number of document contain the word
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))  # word rating
        for chunk_id, freq in posting:
            denos = freq + k1 * (1 - b + b * (index.doc_len[chunk_id] / avgdl))
            tf = (freq * (k1 + 1)) / denos
            scores[chunk_id] = scores.get(chunk_id, 0) + (idf * tf)

    return scores
