.PHONY: check analysis
check:
	black --check *.py
	isort --check-only *.py
	flake8 *.py
	python -m pytest -q

analysis:
	python analysis.py
	python vision.py --cache work/local
