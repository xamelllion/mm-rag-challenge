"""Segment OCR using local minima in BGE-M3 similarity between neighboring passages."""

import re

import numpy as np
import torch


def units(text, tokenizer):
    """Short paragraph groups. Split long paragraphs at sentence or line boundaries."""
    segments = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        encoded = tokenizer(para, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
        start = 0
        while len(offsets) - start > 128:
            end = start + 128
            for i in range(end, start + 63, -1):
                prev = offsets[i - 1][1]
                if (
                    para[prev - 1 : prev] in ".!?"
                    or "\n" in para[prev : offsets[i][0] + 1]
                ):
                    end = i
                    break
            segments.append(
                (para[offsets[start][0] : offsets[end][0]].strip(), end - start)
            )
            start = end
        if start < len(offsets):
            segments.append((para[offsets[start][0] :].strip(), len(offsets) - start))

    group, size = [], 0
    for segment, length in segments:
        if group and (size >= 64 or size + length > 128):
            yield "\n\n".join(group), size
            group, size = [], 0
        group.append(segment)
        size += length
    if group:
        yield "\n\n".join(group), size


def merge(parts, similarities):
    """Prefer a topic change once a chunk has 128 tokens. Cap at 384."""
    if not parts:
        return
    threshold = np.quantile(similarities, 0.25) if len(similarities) else -1
    group, size = [], 0
    for i, (text, length) in enumerate(parts):
        if group and (
            size + length > 384 or (size >= 128 and similarities[i - 1] <= threshold)
        ):
            yield "\n\n".join(group)
            group, size = [], 0
        group.append(text)
        size += length
    yield "\n\n".join(group)


def chunks(pages, encoder):
    by_page = [
        (p["page_id"], list(units(p["ocr_text"], encoder.tokenizer))) for p in pages
    ]
    texts = [text for _, parts in by_page for text, _ in parts]
    if not texts:
        return
    cls = []
    for i in range(0, len(texts), 32):
        batch = encoder.tokenizer(
            texts[i : i + 32], padding=True, return_tensors="pt"
        ).to("cuda")
        hidden = encoder.model(**batch).last_hidden_state[:, 0]
        cls.append(torch.nn.functional.normalize(hidden.float(), dim=-1).cpu())
    vectors = torch.cat(cls)
    offset = 0
    for pid, parts in by_page:
        features = vectors[offset : offset + len(parts)]
        offset += len(parts)
        similarities = (features[:-1] * features[1:]).sum(-1).numpy()
        for chunk in merge(parts, similarities):
            yield pid, chunk
