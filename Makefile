.PHONY: check

check:
	black --check scripts tests
	isort --check-only scripts tests
	flake8 scripts tests
	python -m pytest -q
