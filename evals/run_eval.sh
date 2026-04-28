#!/usr/bin/env bash
set -e

# 1. Скачать модели если ещё нет
ollama pull llama3.2:3b
ollama pull mistral:7b

# 2. Установить eval-зависимости
uv sync --group eval

# 3. Проверить что Ollama и все модели работают
uv run python evals/check_ollama.py

# 4. Запустить все три режима — vector / fulltext / hybrid
uv run --group eval python scripts/run_ragas_eval.py --all
