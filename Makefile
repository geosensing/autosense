.PHONY: check tables ms

check:
	black --check scripts tests
	isort --check-only scripts tests
	flake8 scripts tests
	python -m pytest -q

tables:
	python scripts/03_make_tables.py
	Rscript scripts/04_poststrat_and_figs.R

ms: tables
	cd ms && latexmk -xelatex -interaction=nonstopmode main.tex && latexmk -c main.tex
