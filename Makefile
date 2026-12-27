QUESTION = What activation formats does the fused batched MoE layer return in vLLM?

UNANSWERED_DOCS_QUESTIONS = data/datasets/UnansweredQuestions/dataset_docs_public.json
UNANSWERED_CODE_QUESTIONS = data/datasets/UnansweredQuestions/dataset_code_public.json

ANSWERED_DOCS_QUESTIONS = data/datasets/AnsweredQuestions/dataset_docs_public.json
ANSWERED_CODE_QUESTIONS = data/datasets/AnsweredQuestions/dataset_code_public.json

SEARCH_DIR = data/output/search_results/UnansweredQuestions

DOCS_RESULT = $(SEARCH_DIR)/dataset_docs_public.json
CODE_RESULT = $(SEARCH_DIR)/dataset_code_public.json

K = 10


install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

index:
	uv run python -m src index

search:
	@echo "##############################################################"
	uv run python -m src search "$(QUESTION)" --k $(K)
	@echo "##############################################################"

search_docs_dataset:
	@echo "##############################################################"
	uv run python -m src search_dataset $(UNANSWERED_DOCS_QUESTIONS) --k $(K) --save_directory $(SEARCH_DIR)
	@echo "##############################################################"

search_code_dataset:
	@echo "##############################################################"
	uv run python -m src search_dataset $(UNANSWERED_CODE_QUESTIONS) --k $(K) --save_directory $(SEARCH_DIR)
	@echo "##############################################################"

moulinette_docs:
	@echo "##############################################################"
	./moulinette evaluate_student_search_results $(DOCS_RESULT) $(ANSWERED_DOCS_QUESTIONS)
	@echo "##############################################################"

moulinette_code:
	@echo "##############################################################"
	./moulinette evaluate_student_search_results $(CODE_RESULT) $(ANSWERED_CODE_QUESTIONS)
	@echo "##############################################################"

moulinette: moulinette_docs moulinette_code

search_dataset: search_docs_dataset search_code_dataset

answer:
	uv run python -m src answer "$(QUESTION)" --k $(K)

answer_dataset:
	uv run python -m src answer_dataset $(DOCS_RESULT)

clean:
	rm -rf .venv
	rm -rf src/__pycache__
	rm -rf .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
