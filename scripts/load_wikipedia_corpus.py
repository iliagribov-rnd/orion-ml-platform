"""
Загружает статьи Wikipedia в корпус через /v1/ingest.

Usage:
    uv run --group eval python scripts/load_wikipedia_corpus.py
    uv run --group eval python scripts/load_wikipedia_corpus.py --corpus ml-corpus --lang ru
"""

import argparse
import os
import time

import httpx
import wikipediaapi

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8001")

ARTICLES = [
    "Квантизация (машинное обучение)",
    "ONNX",
    "Трансформер (модель машинного обучения)",
    "BERT",
    "Дистилляция знаний",
    "Обратное распространение ошибки",
    "Свёрточная нейронная сеть",
    "Рекуррентная нейронная сеть",
    "Генеративно-состязательная сеть",
    "Метод опорных векторов",
    "Случайный лес",
    "Градиентный бустинг",
    "Векторное представление слов",
    "Механизм внимания",
    "Трансферное обучение",
    "Регуляризация (машинное обучение)",
    "Нормализация пакетов",
    "Функция потерь",
    "Стохастический градиентный спуск",
    "Автоэнкодер",
]


def fetch_article(wiki: wikipediaapi.Wikipedia, title: str) -> tuple[str, str] | None:
    page = wiki.page(title)
    if not page.exists():
        print(f"  не найдена: {title}")
        return None
    text = page.summary + "\n\n" + page.text
    # Ограничиваем до 10000 символов чтобы не перегружать ingest
    return page.fullurl, text[:10000]


def ingest(corpus_id: str, documents: list[dict]) -> dict:
    resp = httpx.post(
        f"{GATEWAY_URL}/v1/corpora/{corpus_id}/ingest",
        json={"documents": documents},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="ml-corpus")
    parser.add_argument("--lang", default="ru")
    parser.add_argument("--batch", type=int, default=3, help="Статей за один ingest-запрос")
    args = parser.parse_args()

    wiki = wikipediaapi.Wikipedia(
        language=args.lang,
        user_agent="orion-ml-deploy/1.0",
    )

    print(f"Загружаю статьи в корпус '{args.corpus}'...\n")

    batch: list[dict] = []
    total_accepted = 0
    total_skipped = 0

    for title in ARTICLES:
        result = fetch_article(wiki, title)
        if result is None:
            continue
        url, text = result
        batch.append({"uri": url, "text": text})
        print(f"  + {title} ({len(text)} символов)")

        if len(batch) >= args.batch:
            resp = ingest(args.corpus, batch)
            total_accepted += resp["accepted"]
            total_skipped += resp["skipped"]
            print(f"    → accepted={resp['accepted']} skipped={resp['skipped']}")
            batch = []
            time.sleep(0.5)

    if batch:
        resp = ingest(args.corpus, batch)
        total_accepted += resp["accepted"]
        total_skipped += resp["skipped"]
        print(f"    → accepted={resp['accepted']} skipped={resp['skipped']}")

    print(f"\nDone. Total: accepted={total_accepted} skipped={total_skipped}")
    print(f"Corpus: {args.corpus}")


if __name__ == "__main__":
    main()
