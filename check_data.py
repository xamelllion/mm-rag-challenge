"""Проверка комплекта MM-RAG и подсчёт страниц, обрезаемых baseline."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from challenge import page_catalog, read_jsonl

DATA = Path("data")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def inspect(token_counts=False):
    catalog = page_catalog(DATA / "pages.jsonl")
    pages = list(read_jsonl(DATA / "pages.jsonl"))
    check(len(catalog) == 25 and len(pages) == 927, "Неполный корпус")
    for doc, ids in catalog.items():
        check(ids == set(range(len(ids))), f"Пропуски в нумерации {doc}")
    images = {DATA / p["image"] for p in pages}
    check(len(images) == len(pages), "Повторяются пути к изображениям")
    for path in sorted(images):
        with Image.open(path) as image:
            check(image.format == "JPEG", f"Не JPEG: {path}")
            image.load()

    docs, gold, seen = {}, set(), set()
    for split, expected in (("dev", 40), ("test", 100)):
        questions = list(read_jsonl(DATA / f"{split}.jsonl"))
        check(len(questions) == expected, f"Неверное число вопросов {split}")
        docs[split] = {q["doc_id"] for q in questions}
        for q in questions:
            qid, doc = q["question_id"], q["doc_id"]
            check(qid not in seen and doc in catalog and q["question"].strip(), qid)
            seen.add(qid)
            if split == "dev":
                ids = q["relevant"]
                check(ids and len(ids) == len(set(ids)) and set(ids) <= catalog[doc], qid)
                gold.update((doc, i) for i in ids)
    check(docs["dev"].isdisjoint(docs["test"]), "Документы dev и test пересекаются")
    check(docs["dev"] | docs["test"] == catalog.keys(), "Есть лишние документы")

    result = {
        "documents": {s: len(d) for s, d in docs.items()},
        "pages": len(pages),
        "pages_per_doc": [min(map(len, catalog.values())), max(map(len, catalog.values()))],
        "empty_ocr": sum(not p["ocr_text"].strip() for p in pages),
        "no_blocks": sum(not p["blocks"] for p in pages),
        "blocks": Counter(b["type"] for p in pages for b in p["blocks"]),
        "pages_by_block": Counter(t for p in pages for t in {b["type"] for b in p["blocks"]}),
        "dev_gold_pages": len(gold),
    }
    if token_counts:
        from transformers import AutoTokenizer

        from baseline import MODEL, REVISION

        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        lengths = tokenizer([p["ocr_text"] for p in pages], truncation=False,
                            return_length=True, verbose=False)["length"]
        long_pages = {(p["doc_id"], p["page_id"]) for p, n in zip(pages, lengths) if n > 512}
        result["truncated"] = len(long_pages)
        result["truncated_dev_gold"] = len(gold & long_pages)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", action="store_true", help="Загрузить токенизатор BGE")
    print(json.dumps(inspect(parser.parse_args().tokens), indent=2, sort_keys=True))
