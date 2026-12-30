.PHONY: help install install-dev test test-unit test-integration test-regression test-adversarial lint typecheck format check clean benchmark docs

help:
	@echo "RAG Intelligence Lab - Development Commands"
	@echo ""
	@echo "Installation:"
	@echo "  install       Install core dependencies"
	@echo "  install-dev   Install core + dev dependencies"
	@echo ""
	@echo "Testing:"
	@echo "  test          Run all tests"
	@echo "  test-unit     Run unit tests only"
	@echo "  test-integration  Run integration tests only"
	@echo "  test-regression   Run regression tests only"
	@echo "  test-adversarial  Run adversarial tests only"
	@echo ""
	@echo "Code Quality:"
	@echo "  lint          Run ruff linter"
	@echo "  typecheck     Run mypy type checker"
	@echo "  format        Format code with ruff"
	@echo "  check         Run lint + typecheck"
	@echo ""
	@echo "Benchmarks:"
	@echo "  benchmark         Run all benchmarks"
	@echo "  benchmark-retrieval  Run retrieval benchmarks"
	@echo "  benchmark-generation Run generation benchmarks"
	@echo "  benchmark-performance Run performance benchmarks"
	@echo ""
	@echo "Documentation:"
	@echo "  docs          Build documentation"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean         Remove build artifacts and caches"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

test:
	pytest

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

test-regression:
	pytest tests/regression -v

test-adversarial:
	pytest tests/adversarial -v

lint:
	ruff check .

typecheck:
	mypy raglab

format:
	ruff format .

check: lint typecheck

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

benchmark: benchmark-retrieval benchmark-generation benchmark-performance

benchmark-retrieval:
	python -m benchmarks.run_retrieval_benchmark

benchmark-generation:
	python -m benchmarks.run_generation_benchmark

benchmark-performance:
	python -m benchmarks.run_performance_benchmark

docs:
	@echo "Documentation in docs/ - render with any Markdown viewer"