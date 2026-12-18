install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

index:
	uv run python -m src index

clean:
	rm -rf .venv
	rm -rf src/__pycache__
	rm -rf .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
