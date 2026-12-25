QUESTION = What activation formats does the fused batched MoE layer return in vLLM?

UNANSWERED_DOCS_QUESTIONS = data/datasets/UnansweredQuestions/dataset_docs_public.json
UNANSWERED_CODE_QUESTIONS = data/datasets/UnansweredQuestions/dataset_code_public.json

ANSWERED_DOCS_QUESTIONS = data/datasets/AnsweredQuestions/dataset_docs_public.json
ANSWERED_CODE_QUESTIONS = data/datasets/AnsweredQuestions/dataset_code_public.json

DOCS_RESULT = ./data/output/search_results/dataset_docs_public.json
CODE_RESULT = ./data/output/search_results/dataset_code_public.json

K = 5


install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

index:
	uv run python -m src index

search: index
	@echo "##############################################################"
	uv run python -m src search "$(QUESTION)" --k $(K)
	@echo "##############################################################"

search_docs_dataset:
	@echo "##############################################################"
	uv run python -m src search_dataset $(UNANSWERED_DOCS_QUESTIONS)
	@echo "##############################################################"

search_code_dataset:
	@echo "##############################################################"
	uv run python -m src search_dataset $(UNANSWERED_CODE_QUESTIONS)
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


clean:
	rm -rf .venv
	rm -rf src/__pycache__
	rm -rf .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
