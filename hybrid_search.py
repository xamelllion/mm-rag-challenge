"""Score all pages of each requested document, then fuse saved scores with weighted RRF."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from challenge import page_catalog, read_jsonl, validate, write_jsonl

ROOT = Path("runs/hybrid")
CHANNELS = ("dense", "sparse", "colbert", "visual")
DEFAULT_WEIGHTS = (1, 1, 1, 2)


def maxsim(query, tokens, lengths):
    """Sum the per-query-token maxima within each page. No padding participates."""
    import torch

    dots = tokens @ query.T
    maxima = torch.segment_reduce(dots.float(), "max", lengths=lengths)
    return maxima.sum(dim=1)


def pack(rows, device):
    import torch

    result = {
        "pages": [r["page_id"] for r in rows],
        "vectors": torch.cat([r["vectors"] for r in rows]).to(device),
        "lengths": torch.tensor([len(r["vectors"]) for r in rows], device=device),
    }
    if "dense" in rows[0]:
        result["dense"] = torch.stack([r["dense"] for r in rows]).to(device)
        result["sparse"] = [r["sparse"] for r in rows]
    return result


def score(query, doc):
    device = doc["vectors"].device
    sims = maxsim(query["vectors"].to(device), doc["vectors"], doc["lengths"])
    if "dense" not in query:
        return {"visual": sims.tolist()}
    dense = doc["dense"] @ query["dense"].to(device)
    sparse = [
        sum(w * page.get(t, 0) for t, w in query["sparse"].items())
        for page in doc["sparse"]
    ]
    return {
        "dense": dense.tolist(),
        "sparse": sparse,
        "colbert": (sims / len(query["vectors"])).tolist(),
    }


def search(channel, splits):
    import torch

    from hybrid_index import MODELS, check_vectors, encoder_for

    folder = ROOT / channel
    stats = json.loads((folder / "stats.json").read_text())
    if tuple(stats["model"]) != MODELS[channel]:
        raise ValueError("Rebuild index for current model revision")
    with torch.inference_mode():
        encoder = encoder_for(channel)
        catalog = page_catalog()
        index = {}
        for doc, ids in catalog.items():
            rows = torch.load(
                folder / f"{doc}.pt", map_location="cpu", weights_only=True
            )
            index[doc] = pack(rows, "cuda")
            if index[doc]["pages"] != sorted(ids):
                raise ValueError(f"Incomplete index: {doc}")
        torch.cuda.synchronize()
        for split in splits:
            results = []
            for q in read_jsonl(f"data/{split}.jsonl"):
                start = time.perf_counter()
                doc = index[q["doc_id"]]
                query = encoder.encode([q["question"]], query=True)[0]
                check_vectors(query)
                scores = score(query, doc)
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                results.append(
                    {
                        "question_id": q["question_id"],
                        "doc_id": q["doc_id"],
                        "pages": doc["pages"],
                        "scores": scores,
                        "ms": elapsed,
                    }
                )
            write_jsonl(folder / f"{split}.scores.jsonl", results)
            info = timings([r["ms"] for r in results])
            info["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
            (folder / f"{split}.json").write_text(json.dumps(info, indent=2))
            print(channel, split, info)


def timings(times):
    return {
        "questions": len(times),
        "search_ms": sum(times),
        "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
    }


def ranks(scores):
    """Rank 1 is best. Assign average rank to ties, including zero lexical scores."""
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite score")
    _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def fuse(pages, scores, weights=DEFAULT_WEIGHTS, k=10):
    if (
        len(weights) != len(CHANNELS)
        or not np.isfinite(weights).all()
        or min(weights) < 0
        or max(weights) == 0
        or not math.isfinite(k)
        or k < 0
    ):
        raise ValueError("Expected non-negative weights with positive sum and k >= 0")
    combined = np.zeros(len(pages))
    for channel, weight in zip(CHANNELS, weights):
        if weight:
            if len(scores[channel]) != len(pages):
                raise ValueError(f"Incorrect score count: {channel}")
            combined += weight / (k + ranks(scores[channel]))
    best = np.lexsort((pages, -combined))[:5]
    return [pages[i] for i in best]


def predictions(split, weights, k, output):
    questions = list(read_jsonl(f"data/{split}.jsonl"))
    catalog = page_catalog()
    cache = []
    for channel, active in [("text", any(weights[:3])), ("visual", weights[3])]:
        if active:
            rows = read_jsonl(ROOT / channel / f"{split}.scores.jsonl")
            cache.append({r["question_id"]: r for r in rows})
    answers, times = [], []
    for q in questions:
        qid, doc = q["question_id"], q["doc_id"]
        pages = sorted(catalog[doc])
        scores, ms = {}, 0
        for records in cache:
            row = records[qid]
            if row["doc_id"] != doc or row["pages"] != pages:
                raise ValueError(f"Stale scores for {qid}")
            scores.update(row["scores"])
            ms += row["ms"]
        start = time.perf_counter()
        answers.append(
            {"question_id": qid, "page_ids": fuse(pages, scores, weights, k)}
        )
        times.append(ms + 1000 * (time.perf_counter() - start))
    validate(questions, answers, catalog)
    write_jsonl(output, answers)
    print(split, output, timings(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["text", "visual", "fuse"])
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    parser.add_argument(
        "--weights",
        type=float,
        nargs=4,
        default=DEFAULT_WEIGHTS,
        metavar=tuple(c.upper() for c in CHANNELS),
    )
    parser.add_argument("--k", type=float, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    splits = ["dev", "test"] if args.split == "both" else [args.split]
    if args.action == "fuse":
        if args.output and args.split == "both":
            parser.error("--output requires a single split")
        for split in splits:
            predictions(
                split, args.weights, args.k, args.output or Path(f"runs/{split}.jsonl")
            )
    else:
        search(args.action, splits)


if __name__ == "__main__":
    main()
