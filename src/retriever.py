from typing import Dict, Set
import math

from src.models import BM25Index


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
