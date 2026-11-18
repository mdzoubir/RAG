from typing import Dict, List
from src.models import BM25Index
import math

def bm25_scores(
        index: BM25Index, query_tokens: List[str], k1=1.5, b=0.75
    ) -> Dict[int, float]:
    scores = {}
    n = index.n_chunks
    avgdl = index.avgdl if index.n_chunks != 0 else 1
    for token in query_tokens:
        posting = index.postings.get(token)
        if posting is None:
            continue
        df = len(posting)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
