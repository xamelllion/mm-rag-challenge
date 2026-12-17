#!/usr/bin/env bash
# Run from the repository root in the CUDA environment.
set -euo pipefail

python hybrid_index.py visual --batch-size 2
python hybrid_search.py visual --split both
python hybrid_index.py text --batch-size 4
python hybrid_search.py text --split both
python hybrid_search.py fuse --split both
python evaluate.py runs/dev.jsonl
python evaluate.py runs/test.jsonl --questions data/test.jsonl
