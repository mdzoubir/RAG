*This project has been created as part of the 42 curriculum by mzoubir.*

# RAG against the machine

## Description

This project is a Retrieval-Augmented Generation (RAG) system that answers questions about the vLLM codebase (version 0.10.1). It indexes the repository, retrieves the snippets most relevant to a question with BM25, and passes them to a small local model, `Qwen/Qwen3-0.6B`, which writes an answer based on that context.

The goal is to find the right source locations (file path and character range) and to measure retrieval quality with recall@k.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- Enough free disk space for PyTorch and the model weights (several GB)

### Installation

```bash
make install        # runs uv sync
```

Put the vLLM repository in `data/raw/` and the question datasets in `data/datasets/`.

### Makefile rules

| Rule | Action |
|------|--------|
| `make index` | Build the BM25 index in `data/processed/` |
| `make search` | Search a sample question |
| `make search_dataset` | Run retrieval on the docs and code datasets |
| `make moulinette` | Score the results (the `moulinette` binary must be at the root) |
| `make answer` | Answer a sample question |
| `make answer_dataset` | Generate answers for the docs dataset |
| `make lint` | Run flake8 and mypy |
| `make debug` | Start the program with pdb |
| `make clean` | Remove the virtual environment and caches |

## System architecture

```
data/raw ──> chunker ──> indexer ──> data/processed/chunks.json
                                              │
question ──> tokenizer ──> retriever (BM25) <─┘
                                  │
                           top-k source spans
                                  │
                     context builder ──> Qwen3-0.6B ──> answer
```

| File | Role |
|------|------|
| `src/chunker.py` | Splits files into chunks with character offsets |
| `src/indexer.py` | Reads files, tokenizes chunks, builds, saves and loads the index |
| `src/retriever.py` | Ranks chunks with BM25 |
| `src/generate.py` | Loads the model and generates answers |
| `src/models.py` | Pydantic models exchanged between the stages |
| `src/__main__.py` | Command-line interface (Python Fire) |

## Chunking strategy

Only `.py`, `.md` and `.txt` files are indexed. Each chunk keeps its file path and its start and end character positions.

- **Python files:** the file is parsed with `ast`, and a new chunk starts at each top-level function or class.
- **Markdown and text files:** a new chunk starts at each heading. Lines starting with `#` inside fenced code blocks are ignored.

A section longer than the maximum size is cut at the last newline that fits, or at the size limit if there is no newline. The maximum size is set with `--max_chunk_size` (default and upper limit: 2000 characters).

## Retrieval method

Retrieval uses **BM25** on an inverted index (`term -> [(chunk_id, frequency)]`).

**Tokenization:** text is split into alphanumeric words and lowercased. Identifiers are also split into their parts, so `getUserName` produces `getusername`, `get`, `user` and `name`. This lets a question match both the exact identifier and plain words. The file path is tokenized together with the chunk text.

**Ranking:** for each distinct query term, the score combines:

- **IDF:** rare terms weigh more than common ones.
- **Term frequency,** with saturation controlled by `k1 = 1.5`.
- **Length normalization,** controlled by `b = 0.75`, so long chunks are not favoured just for being long.

The `k` highest-scoring chunks are returned.

## Answer generation

The text of the retrieved spans is read back from the files and joined into a context with a fixed character budget. The system prompt asks the model to answer only from this context, to be concise, and to say when it does not know. Decoding is greedy (`do_sample=False`), so the same input gives the same output.

## Performance analysis

Measured with the moulinette on the public datasets, with `k = 10` and a chunk size of 2000.

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required Recall@5 |
|---------|----------|----------|----------|-----------|-------------------|
| Docs (100 questions) | 61.0% | 75.0% | 82.0% | 86.0% | 80% |
| Code (99 questions) | 48.5% | 71.7% | 79.8% | 86.9% | 50% |

An earlier version scored 81.0% on docs and 66.7% on code at recall@5, so the later changes mostly helped code retrieval.

| Step | Observed |
|------|----------|
| Indexing | 1965 files and 18983 chunks, well under the 5-minute limit |
| Searching 100 questions | about 3 seconds in the search loop |

Answer generation runs on the model and is much slower than retrieval, especially on a CPU.

## Design decisions

- **BM25 over TF-IDF:** it limits the effect of repeated terms and accounts for chunk length.
- **Separate chunkers:** code and documentation have different natural boundaries.
- **Index stored as JSON:** it is validated by a Pydantic model on load and easy to inspect.
- **Text not stored in the index:** only offsets are saved, and the text is read from the source files when an answer is generated.
- **Model loaded once per dataset run:** it is reused for every question.

## Challenges faced

| Challenge | Solution |
|-----------|----------|
| Questions use plain words while code uses identifiers | Index both whole identifiers and their parts |
| Makefile commands read and wrote different folders | Define the results folder once in a variable |

## Example usage

```bash
# Build the index
uv run python -m src index --max_chunk_size 2000

# Search one question
uv run python -m src search "How to configure the OpenAI server?" --k 5

# Search a whole dataset
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

# Answer one question
uv run python -m src answer "How to configure the OpenAI server?" --k 5

# Answer a whole dataset
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions

# Measure recall@k
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

## Resources

- [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Retrieval-Augmented Generation paper (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [vLLM](https://github.com/vllm-project/vllm)

### Use of AI

An AI assistant (Claude) was used to:

- suggest fixes and ways to improve recall;
- draft this README, which I then reviewed.
