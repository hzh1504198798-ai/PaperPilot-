from __future__ import annotations

import argparse
import json

from core.services import rebuild_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse PDF papers and build the hybrid index.")
    parser.add_argument("--no-tables", action="store_true", help="Skip PDF table extraction.")
    parser.add_argument("--provider", choices=["auto", "qwen", "hash"], default="auto",
                        help="Embedding backend for the rebuilt index (default: auto).")
    args = parser.parse_args()
    provider = None if args.provider == "auto" else args.provider
    result = rebuild_index(include_tables=not args.no_tables, provider=provider)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
