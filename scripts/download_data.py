#!/usr/bin/env python3
"""
Download training data from Project Gutenberg for MemoryLM.

Downloads classic literature books and combines them into a single
training corpus. No API key or authentication required.

Usage:
    python -m scripts.download_data
    python -m scripts.download_data --output data/corpus.txt --max-chars 500000
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import requests
except ImportError:
    raise SystemExit(
        "requests is required: pip install requests\n"
        "Or use the built-in demo data: python -m scripts.generate_demo_data"
    )

BOOKS = {
    "Alice in Wonderland": "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    "Pride and Prejudice": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    "Sherlock Holmes": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
    "Frankenstein": "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    "Great Expectations": "https://www.gutenberg.org/cache/epub/1400/pg1400.txt",
    "A Tale of Two Cities": "https://www.gutenberg.org/cache/epub/98/pg98.txt",
    "Moby Dick": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
}


def download_book(name: str, url: str) -> str:
    """Download a book and strip the Project Gutenberg header/footer."""
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    text = r.text

    start = text.find("*** START OF")
    if start != -1:
        start = text.find("\n", start) + 1
    else:
        start = 0

    end = text.find("*** END OF")
    if end == -1:
        end = len(text)

    return text[start:end].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download training data")
    parser.add_argument(
        "--output", type=str, default="data/corpus.txt",
        help="Output file path",
    )
    parser.add_argument(
        "--max-chars", type=int, default=0,
        help="Limit corpus to N characters (0 = no limit, use all)",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_text = []
    for name, url in BOOKS.items():
        try:
            text = download_book(name, url)
            all_text.append(text)
            print(f"  Downloaded {name}: {len(text):,} chars")
        except Exception as e:
            print(f"  FAILED {name}: {e}")

    combined = "\n\n".join(all_text)

    if args.max_chars > 0:
        combined = combined[:args.max_chars]
        print(f"\n  Trimmed to {args.max_chars:,} characters")

    out_path.write_text(combined, encoding="utf-8")
    print(f"\n  Corpus written to {out_path}")
    print(f"  Total size: {len(combined):,} characters")
    print(f"  Books: {len(all_text)}")


if __name__ == "__main__":
    main()
