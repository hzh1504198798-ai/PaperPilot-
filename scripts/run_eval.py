from __future__ import annotations

import argparse
import json

from core.evaluation import run_evaluation
from core.index import HybridIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25, dense, and RRF retrieval.")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    report = run_evaluation(HybridIndex(), k=args.k)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
