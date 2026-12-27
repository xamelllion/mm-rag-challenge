"""Индексы BGE-M3 и ColQwen2. Одна модель на процесс, один файл на документ."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from mmrag.challenge import read_jsonl

ROOT = Path("runs/hybrid")
MODELS = {
    "visual": ("vidore/colqwen2-v1.0-hf", "ddc07d2317c80f75fc742b7362ee9ad1912908f9"),
    "text": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
}


def lexical_weights(ids, weights, skip):
    """M3 assigns each subword its maximum positive weight over occurrences."""
    out = {}
    for token, weight in zip(ids, weights, strict=True):
        if token not in skip and weight > out.get(token, 0):
            out[token] = weight
    return out


class TextEncoder:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        name, revision = MODELS["text"]
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.skip = set(self.tokenizer.all_special_ids)
        self.model = (
            AutoModel.from_pretrained(
                name, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )

        # The two learned projections are distributed separately from XLM-R.
        def load_head(filename):
            path = hf_hub_download(name, filename, revision=revision)
            state = torch.load(path, map_location="cpu", weights_only=True)
            out_dim, in_dim = state["weight"].shape
            layer = torch.nn.Linear(in_dim, out_dim)
            layer.load_state_dict(state)
            return layer.eval().half().cuda()

        self.sparse = load_head("sparse_linear.pt")
        self.colbert = load_head("colbert_linear.pt")

    def encode(self, items, query):
        texts = items if query else [p["ocr_text"] for p in items]
        batch = self.tokenizer(
            texts, padding=True, return_tensors="pt", truncation=False
        )
        if batch.input_ids.shape[1] > 8192:
            raise ValueError("BGE-M3 context exceeded")
        ids = batch.input_ids.tolist()
        lengths = batch.attention_mask.sum(1).tolist()
        hidden = self.model(**batch.to("cuda")).last_hidden_state
        dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu()
        weights = self.sparse(hidden).squeeze(-1).relu().cpu()
        if not torch.isfinite(weights).all():
            raise ValueError("Invalid sparse weights")
        vectors = torch.nn.functional.normalize(
            self.colbert(hidden[:, 1:]).float(), dim=-1
        )
        return [
            {
                "dense": dense[i].clone(),
                "sparse": lexical_weights(
                    ids[i][:n], weights[i, :n].tolist(), self.skip
                ),
                "vectors": vectors[i, : n - 1].half().cpu(),
            }
            for i, n in enumerate(lengths)
        ]


class VisualEncoder:
    def __init__(self):
        from transformers import ColQwen2ForRetrieval, ColQwen2Processor

        name, revision = MODELS["visual"]
        self.processor = ColQwen2Processor.from_pretrained(name, revision=revision)
        self.model = (
            ColQwen2ForRetrieval.from_pretrained(
                name, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )

    def encode(self, items, query):
        if query:
            batch = self.processor.process_queries(items)
        else:
            images = []
            for item in items:
                with Image.open(Path("data") / item["image"]) as image:
                    images.append(image.convert("RGB"))
            batch = self.processor.process_images(images)
        batch = batch.to("cuda")
        vectors = self.model(**batch).embeddings
        return [
            {"vectors": v[m.bool()].half().cpu()}
            for v, m in zip(vectors, batch["attention_mask"])
        ]


def encoder_for(channel):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Use a CUDA GPU for encoding. Cached scores can be fused on CPU."
        )
    return VisualEncoder() if channel == "visual" else TextEncoder()


def check_vectors(row):
    vectors = row["vectors"]
    if (
        not len(vectors)
        or not torch.isfinite(vectors).all()
        or (vectors.norm(dim=1) < 0.9).any()
    ):
        raise ValueError("Invalid token embeddings")
    if "dense" in row and not torch.isfinite(row["dense"]).all():
        raise ValueError("Invalid dense embedding")


@torch.inference_mode()
def build(channel, batch_size):
    dest = ROOT / channel
    dest.mkdir(parents=True, exist_ok=True)
    encoder = encoder_for(channel)
    # Do not let search accept a partially rebuilt index.
    (dest / "stats.json").unlink(missing_ok=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    docs = defaultdict(list)
    for page in read_jsonl("data/pages.jsonl"):
        docs[page["doc_id"]].append(page)
    count = size = 0
    for doc, pages in sorted(docs.items()):
        pages.sort(key=lambda p: p["page_id"])
        rows = []
        for pos in range(0, len(pages), batch_size):
            items = pages[pos : pos + batch_size]
            features = encoder.encode(items, query=False)
            for page, row in zip(items, features, strict=True):
                check_vectors(row)
                rows.append(dict(page_id=page["page_id"], **row))
        path = dest / f"{doc}.pt"
        torch.save(rows, path)
        size += path.stat().st_size
        count += len(rows)
        print(
            f"{channel} {doc} {count} pages, {time.perf_counter() - start:.1f} s",
            flush=True,
        )
    stats = {
        "model": MODELS[channel],
        "pages": count,
        "batch_size": batch_size,
        "index_bytes": size,
        "seconds": time.perf_counter() - start,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    build(args.channel, args.batch_size)
