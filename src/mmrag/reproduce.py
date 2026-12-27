"""Build scores and reproduce the variant 11 predictions and dev metrics."""

import argparse
import json
import subprocess
import sys

from mmrag.challenge import page_catalog, read_jsonl
from mmrag.evaluate import evaluate
from mmrag.rank import OUT, run

GPU_STEPS = (
    ("hybrid_index", "visual", "--batch-size", "2"),
    ("hybrid_search", "visual", "--split", "both"),
    ("region_search", "crops", "--split", "both"),
    ("hybrid_index", "text", "--batch-size", "4"),
    ("hybrid_search", "text", "--split", "both"),
    ("region_search", "chunks", "--split", "both"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-scores",
        action="store_true",
        help="Reuse saved scores in runs/ and run ranking and evaluation on CPU.",
    )
    args = parser.parse_args()
    output_dir = OUT / "11"

    try:
        if not args.from_scores:
            # Separate processes release model memory on the GPU between stages.
            for module, *options in GPU_STEPS:
                print(f"Running mmrag.{module} {' '.join(options)}", flush=True)
                subprocess.run(
                    [sys.executable, "-m", f"mmrag.{module}", *options], check=True
                )

        catalog = page_catalog()
        for split in ("dev", "test"):
            predictions = output_dir / f"{split}.jsonl"
            run(split, predictions)
            result = evaluate(
                list(read_jsonl(f"data/{split}.jsonl")),
                read_jsonl(predictions),
                catalog,
            )
            if split == "dev":
                metrics_path = output_dir / "dev.metrics.json"
                metrics_json = json.dumps(result, indent=2)
                metrics_path.write_text(metrics_json + "\n", encoding="utf-8")
                print(f"Dev metrics in {metrics_path}\n{metrics_json}")
            else:
                print(f"Test format validated for {result['count']} questions.")
    except subprocess.CalledProcessError as error:
        parser.exit(
            1,
            f"Pipeline stage failed (exit {error.returncode}). See the output above.\n",
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
