import math


def idf(total_chunks: int, dft: int) -> float:
    return math.log(total_chunks / dft)
