import sys
import os
import fire
from tqdm import tqdm

from src.indexer import build_index, load_index, save_index
from src.models import MinimalSearchResults, RagDataset, StudentSearchResults
from src.retriever import retrieve


def index(
    max_chunk_size: int = 2000,
    data_dir: str = "data/raw",
    out_dir: str = "data/processed"
) -> None:
    if 0 >= max_chunk_size or max_chunk_size > 2000:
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
    query: str,
    k: int = 5,
    index_dir: str = "data/processed"
) -> None:
    if k <= 0:
        raise ValueError("k must be > 0")
    if not str(query).strip():
        raise ValueError("Query must not be empty")
    bm25_index = load_index(index_dir)
    if bm25_index is None:
        raise ValueError("A problem happen to read the out dir file")
    result = retrieve(bm25_index, query, top_k=k)
    for (source, _) in result:
        print(
            f"{source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/output/search_results",
    index_dir: str = "data/processed"
) -> None:
    if k <= 0:
        raise ValueError("k must be > 0")
    # try:
    #     with open(dataset_path, "r", encoding="utf-8") as f:
    #         data = f.read()
    #     dataset = RagDataset.model_validate_json(data)
    # except Exception:
    #     raise ValueError("error happen")
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = f.read()
        dataset = RagDataset.model_validate_json(data)
    except Exception as e:
        raise ValueError(f"Failed to load dataset: {e}")
    results = []
    bm25_index = load_index(index_dir)

    if bm25_index is None:
        raise ValueError("A problem happen to read the out dir file")

    for data in tqdm(dataset.rag_questions, desc="Searching"):
        if not data.question.strip():
            sources = []
        else:
            sources = [src for src, _ in retrieve(bm25_index, data.question, top_k=k)]
        results.append(
            MinimalSearchResults(
                question_id=data.question_id,
                question=data.question,
                retrieved_sources=sources
            )
        )
    output = StudentSearchResults(search_results=results, k=k)
    os.makedirs(save_directory, exist_ok=True)
    out_path = os.path.join(save_directory, os.path.basename((dataset_path)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {out_path}")


if __name__ == "__main__":
    try:
        fire.Fire(
            {
                "index": index,
                "search": search,
                "search_dataset": search_dataset
            }
        )
    except Exception as e:
        print("Error :", e, file=sys.stderr)
