"""Сравнение вкладов четырёх каналов по кэшу оценок. Только dev."""

import json
from pathlib import Path

from challenge import page_catalog, read_jsonl
from evaluate import evaluate
from hybrid_search import ROOT, predictions

CONFIGS = {
    "dense": (1, 0, 0, 0),
    "sparse": (0, 1, 0, 0),
    "colbert": (0, 0, 1, 0),
    "m3": (1, 1, 1, 0),
    "visual": (0, 0, 0, 1),
    "hybrid_1": (1, 1, 1, 1),
    "hybrid_2": (1, 1, 1, 2),
    "hybrid_3": (1, 1, 1, 3),
}


def main():
    folder = ROOT / "experiments"
    questions = list(read_jsonl("data/dev.jsonl"))
    catalog = page_catalog()
    results = {}
    paths = {
        "baseline": Path("runs/base/dev.jsonl"),
        "bm25": Path("runs/bm25/dev.jsonl"),
    }
    for label, weights in CONFIGS.items():
        paths[label] = folder / f"{label}.jsonl"
        predictions("dev", weights, 10, paths[label])
    for label, path in paths.items():
        if path.exists():
            results[label] = evaluate(questions, read_jsonl(path), catalog)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2))
    print(
        "method          recall    ndcg     mrr     all    text   table  visual   multi"
    )
    for label, result in results.items():
        values = [
            result["overall"][key]
            for key in ("recall@5", "ndcg@5", "mrr@5", "all_evidence@5")
        ]
        values.extend(
            result["categories"][cat]["recall@5"]
            for cat in ("text", "table", "visual", "multi")
        )
        print(f"{label:14}" + "".join(f"{value:8.2%}" for value in values))


if __name__ == "__main__":
    main()
