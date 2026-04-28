"""
Проверка что Ollama работает и все нужные модели доступны.

Usage:
    uv run python evals/check_ollama.py
"""

import os
import sys

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")

import ollama

OLLAMA_URL = "http://localhost:11434"
REQUIRED_MODELS = ["llama3.2:3b", "mistral:7b"]


def check_connection() -> bool:
    try:
        client = ollama.Client(host=OLLAMA_URL)
        client.list()
        print(f"✓ Ollama доступна на {OLLAMA_URL}")
        return True
    except Exception as e:
        print(f"✗ Ollama недоступна: {e}")
        return False


def check_models() -> list[str]:
    client = ollama.Client(host=OLLAMA_URL)
    available = {
        m.model.split(":")[0] + ":" + m.model.split(":")[1] if ":" in m.model else m.model
        for m in client.list().models
    }
    missing = []
    for model in REQUIRED_MODELS:
        if model in available or model.split(":")[0] in available:
            print(f"✓ {model}")
        else:
            print(f"✗ {model} — не найдена (ollama pull {model})")
            missing.append(model)
    return missing


def check_embeddings() -> bool:
    try:
        client = ollama.Client(host=OLLAMA_URL)
        result = client.embeddings(model="nomic-embed-text", prompt="test")
        dim = len(result.embedding)
        print(f"✓ nomic-embed-text embeddings: dim={dim}")
        return True
    except Exception as e:
        print(f"✗ Embeddings failed: {e}")
        return False


def check_generation() -> bool:
    try:
        client = ollama.Client(host=OLLAMA_URL)
        result = client.generate(model="llama3.2:3b", prompt="Say 'ok' and nothing else.")
        print(f"✓ llama3.2:3b generation: '{result.response.strip()[:50]}'")
        return True
    except Exception as e:
        print(f"✗ Generation failed: {e}")
        return False


def main() -> None:
    print("=== Проверка Ollama ===\n")

    if not check_connection():
        print("\nRun: ollama serve")
        sys.exit(1)

    print("\n--- Модели ---")
    missing = check_models()

    print("\n--- Функциональность ---")
    emb_ok = check_embeddings()
    gen_ok = check_generation()

    print()
    if missing:
        print("Missing models — run:")
        for m in missing:
            print(f"  ollama pull {m}")

    if not emb_ok or not gen_ok or missing:
        sys.exit(1)

    print("Всё готово к запуску eval.")


if __name__ == "__main__":
    main()
