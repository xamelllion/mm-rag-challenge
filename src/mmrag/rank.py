"""Produce the final top five from full-page, crop and OCR chunk scores."""

import argparse
import re
from pathlib import Path

import numpy as np

from mmrag.challenge import page_catalog, read_jsonl, validate, write_jsonl
from mmrag.hybrid_search import CHANNELS, DEFAULT_WEIGHTS, ROOT, ranks

OUT = Path("runs/regions")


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


def combine(question, ids, page_scores, image_pages, crops, chunks):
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
    visual_order = [ids[i] for i in np.lexsort((ids, -np.asarray(visual)))]
    return prioritize(question, order, visual_order, image_pages)


def run(split, output):
    questions = list(read_jsonl(f"data/{split}.jsonl"))
    catalog = page_catalog()
    with_image = {doc: set() for doc in catalog}
    for page in read_jsonl("data/pages.jsonl"):
        if any(b["type"] == "image" for b in page["blocks"]):
            with_image[page["doc_id"]].add(page["page_id"])

    cache = {}
    for channel, root in (
        ("text", ROOT),
        ("visual", ROOT),
        ("crops", OUT),
        ("chunks", OUT),
    ):
        rows = list(read_jsonl(root / channel / f"{split}.scores.jsonl"))
        cache[channel] = {r["question_id"]: r for r in rows}
        if len(cache[channel]) != len(rows) or len(rows) != len(questions):
            raise ValueError(f"Incorrect number of queries: {channel}")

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
            features["crops"],
            features["chunks"],
        )
        answers.append({"question_id": qid, "page_ids": ranked})

    validate(questions, answers, catalog)
    write_jsonl(output, answers)
    print(f"{split}: {len(answers)} predictions in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.split == "both":
        parser.error("--output requires a single split")
    for split in ["dev", "test"] if args.split == "both" else [args.split]:
        run(split, args.output or OUT / "11" / f"{split}.jsonl")


if __name__ == "__main__":
    main()
