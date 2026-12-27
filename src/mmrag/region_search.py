"""Score image/table crops and semantic OCR chunks on one T4, one document at a time."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from mmrag.challenge import read_jsonl, write_jsonl
from mmrag.hybrid_index import check_vectors, encoder_for
from mmrag.hybrid_search import pack, score

DEST = Path("runs/regions")


def crop_block(image, block):
    """Map PDF coordinates to JPEG and keep context around captions and axes."""
    width, height = image.size
    w, h = block["page_size"]
    left, top, right, bottom = block["bbox"]
    box = (
        max(0, math.floor((left / w - 0.03) * width)),
        max(0, math.floor((top / h - 0.03) * height)),
        min(width, math.ceil((right / w + 0.03) * width)),
        min(height, math.ceil((bottom / h + 0.03) * height)),
    )
    region = image.crop(box)
    # Increase the number of visual patches for small blocks.
    scale = min(2, 400 / math.sqrt(region.width * region.height))
    if scale > 1:
        region = region.resize(
            (round(region.width * scale), round(region.height * scale)),
            Image.Resampling.BICUBIC,
        )
    return region


def images(pages):
    for p in pages:
        blocks = [b for b in p["blocks"] if b["type"] in ("image", "table")]
        if blocks:
            with Image.open(Path("data") / p["image"]) as source:
                image = source.convert("RGB")
                for block in blocks:
                    yield p["page_id"], crop_block(image, block)


def encode_regions(encoder, pages, kind, batch_size):
    if kind == "crops":
        items = sorted(images(pages), key=lambda r: r[1].width * r[1].height)
    else:
        from mmrag.semantic_chunks import chunks

        items = sorted(chunks(pages, encoder), key=lambda r: len(r[1]))
    rows = []
    for pos in range(0, len(items), batch_size):
        batch = items[pos : pos + batch_size]
        values = [item for _, item in batch]
        if kind == "crops":
            inputs = encoder.processor.process_images(values).to("cuda")
            vectors = encoder.model(**inputs).embeddings
            features = [
                {"vectors": v[m.bool()].half().cpu()}
                for v, m in zip(vectors, inputs["attention_mask"], strict=True)
            ]
        else:
            features = encoder.encode([{"ocr_text": x} for x in values], query=False)
        for (page_id, _), feature in zip(batch, features, strict=True):
            check_vectors(feature)
            rows.append(dict(feature, page_id=page_id))
    return rows


def page_max(page_ids, region_pages, scores):
    # A missing crop is distinct from a zero similarity.
    result = {}
    for key, values in scores.items():
        best = {}
        for page, value in zip(region_pages, values, strict=True):
            if not math.isfinite(value):
                raise ValueError(f"Invalid score for page {page}")
            best[page] = max(value, best.get(page, -math.inf))
        result[key] = [best.get(pid) for pid in page_ids]
    return result


@torch.inference_mode()
def run(kind, splits):
    batch_size = 3 if kind == "crops" else 8
    encoder = encoder_for("visual" if kind == "crops" else "text")
    pages = defaultdict(list)
    for p in read_jsonl("data/pages.jsonl"):
        pages[p["doc_id"]].append(p)
    for split in splits:
        questions = defaultdict(list)
        for q in read_jsonl(f"data/{split}.jsonl"):
            questions[q["doc_id"]].append(q)
        count = 0
        results = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for doc, queries in sorted(questions.items()):
            ids = sorted(p["page_id"] for p in pages[doc])
            rows = encode_regions(encoder, pages[doc], kind, batch_size)
            count += len(rows)
            index = pack(rows, "cuda") if rows else None
            for q in queries:
                features = {}
                if index:
                    query = encoder.encode([q["question"]], query=True)[0]
                    check_vectors(query)
                    features = page_max(ids, index["pages"], score(query, index))
                results.append(
                    {
                        "question_id": q["question_id"],
                        "doc_id": doc,
                        "pages": ids,
                        "scores": features,
                    }
                )
            del index, rows
            print(
                kind,
                split,
                doc,
                count,
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        torch.cuda.synchronize()
        stats = {
            "regions": count,
            "seconds": time.perf_counter() - start,
            "batch_size": batch_size,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        write_jsonl(DEST / kind / f"{split}.scores.jsonl", results)
        (DEST / kind / f"{split}.json").write_text(json.dumps(stats, indent=2))
        print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["crops", "chunks"])
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    args = parser.parse_args()
    run(args.kind, ["dev", "test"] if args.split == "both" else [args.split])
