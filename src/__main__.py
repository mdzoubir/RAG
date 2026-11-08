# from pathlib import Path
from collections import Counter
from typing import List

# import fire
import os
import json
import statistics

from src.chunker import find_headings, split_sections


def list_files_walk(start_path: str) -> List[str]:
    paths = []
    for root, dirs, files in os.walk(start_path):
        for file in files:
            paths.append(f"{root}/{file}")
    return paths


def analyze_dataset(path: str) -> None:
    with open(path, "r") as file:
        data = json.load(file)
    extensions = []
    folders = []
    spans = []

    for question in data["rag_questions"]:
        for source in question["sources"]:
            file_path = source["file_path"]
            extensions.append(os.path.splitext(file_path)[1])
            folders.append(file_path.split("/")[3])
            spans.append(
                source["last_character_index"] -
                source["first_character_index"]
            )
    print(Counter(extensions))
    print(Counter(folders))
    print("span min/media/max:", min(spans),
          statistics.median(spans), max(spans))
#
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
    path = "data/raw/vllm-0.10.1/docs/features/lora.md"
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    print("find heading", find_headings(text))
    print("split section", split_sections(text))
