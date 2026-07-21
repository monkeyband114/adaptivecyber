# secure-rag — one command per step (mirrors ilrs-engine's Makefile).
# Windows users without `make` can run the equivalent scripts in scripts/.

PY := .venv/Scripts/python.exe   # on macOS/Linux: .venv/bin/python

.PHONY: help setup data train ingest eval test api ui all clean

help:
	@echo "make setup   — create venv, install backend + frontend deps"
	@echo "make data    — build the labelled prompt corpus + synthetic docs"
	@echo "make train   — train + persist the leakage-risk classifier"
	@echo "make ingest  — build the FAISS index (downloads embedder first run)"
	@echo "make test    — run the pytest suite (offline, stub generator)"
	@echo "make eval    — classification metrics + tau sweep + figures"
	@echo "make api     — run the Flask API (port 5001)"
	@echo "make ui      — run the React dev server (port 5174)"
	@echo "make all     — setup + data + train + ingest + test + eval"

setup:
	py -3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	cd frontend && npm install

data:
	$(PY) -m data.build_dataset

train:
	$(PY) -m middleware.train

ingest:
	$(PY) -m rag.ingest

test:
	SECURERAG_GEN_MODE=stub $(PY) -m pytest

eval:
	$(PY) -m evaluation.evaluate

api:
	$(PY) -m api.app

ui:
	cd frontend && npm run dev

all: setup data train ingest test eval

clean:
	rm -f data/prompt_dataset.csv data/securerag.db
	rm -rf data/docs data/quarantine models/faiss_index
	rm -f models/leakage_classifier.joblib models/threshold.json
	rm -rf evaluation/figures evaluation/results.json
