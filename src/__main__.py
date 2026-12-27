"""Command-line interface for the RAG pipeline."""

import os
import sys
from typing import List
import fire
from tqdm import tqdm

from src.indexer import build_index, load_index, save_index
from src.models import (
    BM25Index,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retriever import retrieve
from src.generate import AnswerGenerator


def _get_index(out_dir: str = "data/processed") -> BM25Index:
    """Load the persisted BM25 index or raise a clear error."""
    bm25_index = load_index(out_dir)
    if bm25_index is None:
        raise ValueError(f"Could not load index from {out_dir}")
    return bm25_index


def index(
    max_chunk_size: int = 2000,
    data_dir: str = "data/raw",
    out_dir: str = "data/processed",
) -> None:
    """Chunk files in data_dir and save the BM25 index."""
    if not 0 < max_chunk_size <= 2000:
        raise ValueError("Chunk size must be 0 < size <= 2000")
    if not os.path.isdir(data_dir):
        raise ValueError(f"Data directory does not exist: {data_dir}")

    bm25_index = build_index(data_dir, max_chunk_size)
    saved_path = save_index(bm25_index, out_dir)
    print(
        f"Ingestion complete! Indexed {bm25_index.n_chunks} chunks "
        f"under {saved_path}"
    )


def search(
    query: str, k: int = 5, index_dir: str = "data/processed"
) -> None:
    """Print the top-k matching source spans for a query."""
    if not isinstance(k, int):
        raise TypeError("K must be int")
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or not str(query).strip():
        return
    bm25_index = _get_index(index_dir)
    for source in retrieve(bm25_index, str(query), top_k=k):
        print(
            f"{source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/output/search_results",
    index_dir: str = "data/processed",
) -> None:
    """Run batch retrieval over a dataset and save results."""
    if not isinstance(k, int):
        raise TypeError("K must be int")
    if k < 0:
        raise ValueError("k must be >= 0")
    bm25_index = _get_index(index_dir)
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = RagDataset.model_validate_json(f.read())
    except Exception as e:
        raise ValueError(f"Failed to load dataset: {e}")
    results = []
    for item in tqdm(dataset.rag_questions, desc="Searching"):
        sources: List[MinimalSource] = []
        if item.question.strip():
            sources = [
                src
                for src in retrieve(bm25_index, item.question, top_k=k)
            ]
        results.append(
            MinimalSearchResults(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=sources,
            )
        )

    output = StudentSearchResults(search_results=results, k=k)
    os.makedirs(save_directory, exist_ok=True)
    out_path = os.path.join(save_directory, os.path.basename(dataset_path))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {out_path}")


def answer(
    query: str,
    k: int = 5,
    index_dir: str = "data/processed"
) -> None:
    if not isinstance(k, int):
        raise TypeError("K must be int")
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or not str(query).strip():
        return
    bm25_index = _get_index(index_dir)
    sources = [src for src in retrieve(bm25_index, str(query), top_k=k)]
    context = format_context(sources)
    answer = AnswerGenerator().generate(
        query, context
    )

    print(answer)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = str(
        "data/output/search_results_and_answer/UnansweredQuestions"
    )
) -> None:
    try:
        with open(student_search_results_path, "r", encoding="utf-8") as f:
            dataset = StudentSearchResults.model_validate_json(f.read())
    except Exception as e:
        raise ValueError(f"Failed to load dataset: {e}")
    answer_generator = AnswerGenerator()
    search_results = []
    for item in tqdm(dataset.search_results, desc="Answering"):
        if item.question.strip():
            context = format_context(item.retrieved_sources)
            answer = answer_generator.generate(item.question, context)
        else:
            answer = ""
        search_results.append(
            MinimalAnswer(
                question_id=item.question_id,
                question=item.question,
                retrieved_sources=item.retrieved_sources,
                answer=answer
            )
        )
    output = StudentSearchResultsAndAnswer(
        search_results=search_results,
        k=dataset.k
    )
    os.makedirs(save_directory, exist_ok=True)
    out_path = os.path.join(save_directory,
                            os.path.basename(student_search_results_path))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_answer_results to {out_path}")


def format_context(
        sources: List[MinimalSource], max_chars: int = 8000) -> str:
    content = ""
    for i, source in enumerate(sources, start=1):
        if len(content) >= max_chars:
            break
        try:
            with open(source.file_path, "r", encoding="utf-8") as f:
                s = f.read()[
                    source.first_character_index:source.last_character_index]
                content += (
                    f"Source {i}: \n file: {source.file_path} \n{s} \n\n")
        except Exception:
            pass
    return content[:max_chars if max_chars < len(content) else len(content)]


if __name__ == "__main__":
    try:
        fire.Fire(
            {
                "index": index,
                "search": search,
                "search_dataset": search_dataset,
                "answer": answer,
                "answer_dataset": answer_dataset
            }
        )
    except Exception as e:
        print("Error:", e, file=sys.stderr)
        sys.exit(1)
