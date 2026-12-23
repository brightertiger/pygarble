PYTHON ?= python

.PHONY: check stability check-generated check-data check-docs test-oldest test-neural test-training benchmark-verify preprint help install install-dev test lint format clean build docs docs-clean docs-serve

help:
	@echo "Available commands:"
	@echo "  benchmark-verify  Recompute preprint benchmark metrics from saved predictions"
	@echo "  preprint          Regenerate preprint figures and tables, build main.pdf"
	@echo "  install      Install the package"
	@echo "  install-dev  Install development dependencies"
	@echo "  test         Run tests"
	@echo "  check        Run the checks CI runs, except the wheel build"
	@echo "  check-generated  Strategy docs and golden outputs match the code"
	@echo "  stability        Report how verdicts hold up under small edits"
	@echo "  check-data       Generated data tables match their pinned source"
	@echo "  check-docs       Strict documentation build and discovery checks"
	@echo "  test-oldest      Run tests on Python 3.10 (needs uv)"
	@echo "  test-neural      Run the tests that need the neural extra"
	@echo "  test-training    Run the training/ tests"
	@echo "  lint         Run linting"
	@echo "  format       Format code"
	@echo "  clean        Clean build artifacts"
	@echo "  build        Build package"
	@echo "  docs         Build documentation"
	@echo "  docs-clean   Clean documentation build"
	@echo "  docs-serve   Serve documentation locally"

install:
	pip install .

install-dev:
	pip install -e ".[dev,docs]"

# CI calls these targets, so each argument list lives here only.
check: lint check-generated check-data test test-oldest test-neural test-training benchmark-verify check-docs

test:
	$(PYTHON) -m pytest $(PYTEST_ARGS)

test-oldest:
	uv run -q --no-project --python 3.10 --with pytest python -m pytest -q

# No network: the tests use fixtures.
test-neural:
	HF_HUB_OFFLINE=1 $(PYTHON) -m pytest $(PYTEST_ARGS) tests/gibberish/strategies/test_neural.py tests/gibberish/strategies/test_subword_classifier.py

# PYTHONPATH: the training scorers are compared with this checkout's package.
test-training:
	cd training && PYTHONPATH="$(CURDIR)" $(PYTHON) -m pytest $(PYTEST_ARGS) tests

check-generated:
	$(PYTHON) tools/update_strategy_docs.py --check
	$(PYTHON) conformance/golden.py --check

# Not part of check yet: the limits are targets for the new scoring.
stability:
	$(PYTHON) conformance/stability.py

# Downloads the pinned word list unless WORDLIST names a copy of it.
check-data:
	$(PYTHON) tools/generate_data.py --check $(if $(WORDLIST),--source "$(WORDLIST)")

check-docs:
	rm -rf docs/_build
	$(PYTHON) -m sphinx -n -W --keep-going -b html docs docs/_build/html
	$(PYTHON) tools/check_discovery.py docs/_build/html

LINT_PATHS = pygarble tests tools conformance paper/scripts docs/_ext training

lint:
	$(PYTHON) -m black --check $(LINT_PATHS)
	$(PYTHON) -m isort --check-only $(LINT_PATHS)
	$(PYTHON) -m flake8 $(LINT_PATHS)
	$(PYTHON) -m mypy pygarble

format:
	$(PYTHON) -m isort $(LINT_PATHS)
	$(PYTHON) -m black $(LINT_PATHS)

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/

build: clean
	python -m build

docs:
	cd docs && make html

docs-clean:
	cd docs && make clean

docs-serve: docs
	cd docs/_build/html && python -m http.server 8000

# Preprint benchmark (paper/scripts/benchmark); needs numpy, not the raw data.
benchmark-verify:
	$(PYTHON) -m paper.scripts.benchmark.verify
	$(PYTHON) -m unittest paper.scripts.benchmark.test_benchmark

# Needs matplotlib (paper/scripts/benchmark/requirements.txt) and tectonic.
TECTONIC ?= tectonic
preprint:
	$(PYTHON) -m paper.scripts.benchmark.figures
	cd paper/preprint && $(TECTONIC) main.tex
