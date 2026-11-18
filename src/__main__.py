# from pathlib import Path
from collections import Counter
from typing import List

# import fire
import os
import json
import statistics

from src.chunker import find_headings, find_python_boundaries, split_sections
from src.indexer import build_corpus, build_index, list_files, tokenizer
from src.retriever import bm25_scores

# if __name__ == "__main__":
#     # fire.Fire({"hello": hello})
#     files = list_files_walk("./data/datasets")
#     for file in files:
#         analyze_dataset(file)


if __name__ == "__main__":
    # print("DOCS")
    # analyze_dataset("data/datasets/AnsweredQuestions/dataset_docs_public.json")
    # print("CODE")
    # analyze_dataset("data/datasets/AnsweredQuestions/dataset_code_public.json")
    # print("Testing the offsets return")
    # path = "data/raw/vllm-0.10.1/docs/features/lora.md"
    path = "./data/raw/vllm-0.10.1/"
    # with open(path, 'r', encoding='utf-8') as f:
    #     text = f.read()
    bm25 = build_index(path)
    question = "What is the sum of 2 + 3"
    print(sorted(bm25_scores(bm25, set(question)).items(), key=lambda item: item[1])[:5])
    # print("find heading", find_headings(text))
    # print("split section", split_sections(path, text))
    # print("python chunker", find_python_boundaries(text))
    # build_corpus("./data/raw/vllm-0.10.1/")
