.PHONY: install test lint volume up down ingest train all

install:
	pip install -e ".[dev]"
test:
	pytest tests/unit tests/integration
lint:
	ruff check src tests
volume:
	docker volume create models_data
up: volume
	docker compose up -d --build
down:
	docker compose down
ingest:
	python flows/ingestion_flow.py
train:
	dvc repro
all: install lint test up
