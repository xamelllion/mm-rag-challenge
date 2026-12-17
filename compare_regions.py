"""Reproduce the dev comparison and create separate test runs without changing variant 7."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from challenge import page_catalog, read_jsonl, validate, write_jsonl
from evaluate import evaluate
from hybrid_search import CHANNELS, DEFAULT_WEIGHTS, ROOT, ranks

OUT = Path("runs/regions")
# Flags: layout + visual top-2, visual crops, semantic text chunks.
VARIANTS = {
    "7": (False, False, False),
    "9": (True, False, False),
    "10": (True, True, False),
    "11": (True, True, True),
    "7+crops": (False, True, False),
    "7+chunks": (False, False, True),
    "9+chunks": (True, False, True),
}


def prioritize(question, order, visual, with_image):
    """Prioritize explicit ranges. Otherwise keep the two best visual pages in the five."""
    match = re.search(r"\bfirst (?:(\d+) )?pages?\b", question.lower())
    if match:
        limit = int(match[1] or 1)
        chart = "chart" in question.lower()
        order = sorted(order, key=lambda p: (p >= limit, chart and p not in with_image))
        return order[:5]
    keep = set(visual[:2])
    keep.update([p for p in order if p not in keep][: 5 - len(keep)])
    return [p for p in order if p in keep]


def combine(question, ids, page_scores, image_pages, layout, crops=None, chunks=None):
    """Use visual maxima and give each text channel a fixed budget in RRF."""
    visual = page_scores["visual"]
    if crops:
        visual = [
            max(page, region) if region is not None else page
            for page, region in zip(visual, crops["visual"], strict=True)
        ]
    combined = np.zeros(len(ids))
    for channel, weight in zip(CHANNELS, DEFAULT_WEIGHTS, strict=True):
        values = visual if channel == "visual" else page_scores[channel]
        contribution = weight / (10 + ranks(values))
        if chunks and channel != "visual":
            # Use page scores for empty OCR. Chunk and page scores have different scales.
            local = [
                page if region is None else region
                for page, region in zip(values, chunks[channel], strict=True)
            ]
            contribution = (contribution + weight / (10 + ranks(local))) / 2
        combined += contribution
    order = [ids[i] for i in np.lexsort((ids, -combined))]
    if not layout:
        return order[:5]
    visual_order = [ids[i] for i in np.lexsort((ids, -np.asarray(visual)))]
    return prioritize(question, order, visual_order, image_pages)


def run(split, variants):
    questions = list(read_jsonl(f"data/{split}.jsonl"))
    catalog = page_catalog()
    with_image = {doc: set() for doc in catalog}
    for page in read_jsonl("data/pages.jsonl"):
        if any(b["type"] == "image" for b in page["blocks"]):
            with_image[page["doc_id"]].add(page["page_id"])
    channels = ["text", "visual"]
    for i, name in enumerate(("crops", "chunks"), start=1):
        if any(VARIANTS[v][i] for v in variants):
            channels.append(name)
    cache = {}
    for channel in channels:
        folder = ROOT if channel in ("text", "visual") else OUT
        rows = list(read_jsonl(folder / channel / f"{split}.scores.jsonl"))
        cache[channel] = {r["question_id"]: r for r in rows}
        if len(cache[channel]) != len(rows) or len(rows) != len(questions):
            raise ValueError(f"Incorrect number of queries: {channel}")
    results = {}
    if split == "dev":
        print(
            "method         recall    ndcg     mrr     all    text   table  visual   multi"
        )
    for label in variants:
        layout, crops, chunks = VARIANTS[label]
        answers = []
        for q in questions:
            qid, doc = q["question_id"], q["doc_id"]
            ids = sorted(catalog[doc])
            features = {}
            for channel, records in cache.items():
                row = records[qid]
                if row["doc_id"] != doc or row["pages"] != ids:
                    raise ValueError(f"Inconsistent {channel} scores for {qid}")
                features[channel] = row["scores"]
            ranked = combine(
                q["question"],
                ids,
                features["text"] | features["visual"],
                with_image[doc],
                layout,
                features["crops"] if crops else None,
                features["chunks"] if chunks else None,
            )
            answers.append({"question_id": qid, "page_ids": ranked})
        validate(questions, answers, catalog)
        write_jsonl(OUT / label / f"{split}.jsonl", answers)
        if split == "dev":
            result = evaluate(questions, answers, catalog)
            results[label] = result
            values = [
                result["overall"][key]
                for key in ("recall@5", "ndcg@5", "mrr@5", "all_evidence@5")
            ]
            values.extend(
                result["categories"][cat]["recall@5"]
                for cat in ("text", "table", "visual", "multi")
            )
            print(f"{label:13}" + "".join(f"{value:8.2%}" for value in values))
    if split == "dev" and set(variants) == set(VARIANTS):
        (OUT / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    args = parser.parse_args()
    for split in ["dev", "test"] if args.split == "both" else [args.split]:
        run(split, args.variants)
