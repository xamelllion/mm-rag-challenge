"""Быстрый контрольный поиск по OCR. Индекс строится в памяти за один запуск."""

import argparse
import math
import re
from collections import Counter, defaultdict

from challenge import read_jsonl, write_jsonl


def tokenize(text):
    return re.findall(r"[a-z]+|[0-9]+", text.casefold())


class BM25:
    """IDF и средняя длина вычисляются внутри заданного документа."""

    def __init__(self, pages):
        self.terms = {pid: Counter(tokenize(text)) for pid, text in pages.items()}
        self.df = Counter(t for terms in self.terms.values() for t in terms)
        self.avg_length = sum(t.total() for t in self.terms.values()) / len(pages) or 1.0

    def scores(self, question, k1=1.2, b=0.75):
        n = len(self.terms)
        weights = {
            t: math.log((n + 1) / (self.df[t] + 0.5))
            for t in dict.fromkeys(tokenize(question)) if t in self.df
        }
        scores = {}
        for pid, terms in self.terms.items():
            norm = k1 * (1 - b + b * terms.total() / self.avg_length)
            scores[pid] = sum(
                w * (k1 + 1) * terms[t] / (terms[t] + norm)
                for t, w in weights.items() if t in terms
            )
        return scores


def build_index(pages):
    docs = defaultdict(dict)
    for p in pages:
        docs[p["doc_id"]][p["page_id"]] = p["ocr_text"]
    return {doc: BM25(texts) for doc, texts in docs.items()}


def predict(index, questions):
    for q in questions:
        scores = index[q["doc_id"]].scores(q["question"])
        ranked = sorted(scores, key=lambda pid: (-scores[pid], pid))
        yield {"question_id": q["question_id"], "page_ids": ranked[:5]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    split = parser.parse_args().split
    index = build_index(read_jsonl("data/pages.jsonl"))
    predictions = predict(index, read_jsonl(f"data/{split}.jsonl"))
    write_jsonl(f"runs/bm25/{split}.jsonl", predictions)
