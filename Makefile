.PHONY: check analysis

PYTHONPATH := src

check:
	black --check src scripts tests
	isort --check-only src scripts tests
	flake8 src scripts tests
	python -m pytest -q

analysis:
	PYTHONPATH=$(PYTHONPATH) python scripts/01_analyze_india_sidewalks.py
	PYTHONPATH=$(PYTHONPATH) python -m autosense.vision --cache work/local
