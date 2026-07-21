# ILRS — one command per step.
# Windows users without `make` can run the equivalent scripts in scripts/.

PY := backend/.venv/Scripts/python.exe   # on macOS/Linux: backend/.venv/bin/python
ROWS ?= 5000

.PHONY: help setup data train api ui eval test all clean

help:
	@echo "make setup  — create venv, install backend + frontend deps"
	@echo "make data   — generate the synthetic dataset (ROWS=5000)"
	@echo "make train  — train the model and persist the artefact"
	@echo "make eval   — 5-fold cross-validation metrics"
	@echo "make test   — run the unit tests"
	@echo "make api    — run the Flask API (port 5000)"
	@echo "make ui     — run the React dev server (port 5173)"
	@echo "make all    — setup + data + train + test + eval"

setup:
	python -m venv backend/.venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r backend/requirements.txt
	cd frontend && npm install

data:
	cd backend && .venv/Scripts/python.exe -m ilrs.datagen --rows $(ROWS)

train:
	cd backend && .venv/Scripts/python.exe -m ilrs.train

eval:
	cd backend && .venv/Scripts/python.exe evaluate.py

test:
	cd backend && .venv/Scripts/python.exe -m pytest

api:
	cd backend && .venv/Scripts/python.exe -m ilrs.app

ui:
	cd frontend && npm run dev

all: setup data train test eval

clean:
	rm -f data/ilrs_synthetic.csv data/ilrs.db data/evaluation_results.*
	rm -f models/ilrs_model.joblib
