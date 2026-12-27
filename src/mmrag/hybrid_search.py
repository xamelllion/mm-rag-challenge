"""Score all pages of each requested document using a full-page index."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from mmrag.challenge import page_catalog, read_jsonl, write_jsonl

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

    from mmrag.hybrid_index import MODELS, check_vectors, encoder_for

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=["text", "visual"])
    parser.add_argument("--split", choices=["dev", "test", "both"], default="dev")
    args = parser.parse_args()
    search(args.channel, ["dev", "test"] if args.split == "both" else [args.split])


if __name__ == "__main__":
    main()
