"""Cut the pinned build inputs in tools/sources/ from their upstream files.

Only needed to move to newer upstream versions; a normal build reads the
committed copies. Upstream locations are in tools/sources/README.md. Reading
the frequency list needs pyarrow.

    python tools/cut_sources.py US.txt GB.txt GLOVE_VOCAB.txt STRINGS.parquet
"""

import argparse
import hashlib
import lzma
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, List

ROOT = Path(__file__).resolve().parent / "sources"
GLOVE_RANKS = 100_000
# A word seen once in a million sentences is most often a typo or a fragment.
MIN_COUNT = 2


def lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").split("\n")


def write(name: str, rows: Iterable[str]) -> None:
    text = "".join(row + "\n" for row in rows).encode("utf-8")
    # A fixed preset and no timestamp: the same rows give the same file.
    packed = lzma.compress(text, preset=9 | lzma.PRESET_EXTREME)
    (ROOT / name).write_bytes(packed)
    print(f"{hashlib.sha256(packed).hexdigest()}  {name} {len(packed)} bytes")


def counts(path: Path) -> List[str]:
    """Lowercase ASCII words with their counts, most frequent first."""
    from pyarrow import parquet

    table = parquet.read_table(path, columns=["text", "frequency"])
    totals: Counter = Counter()
    for text, count in zip(*(column.to_pylist() for column in table.columns)):
        word = (text or "").lower()
        if word.isascii() and word.isalpha():
            totals[word] += count
    ordered = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [f"{word}\t{n}" for word, n in ordered if n >= MIN_COUNT]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("us", "gb", "glove", "strings"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    speller = {word for path in (args.us, args.gb) for word in lines(path)}
    write("esdb-70-us-gb.txt.xz", sorted(speller - {""}))
    write("glove-2024-wikigiga.txt.xz", lines(args.glove)[:GLOVE_RANKS])
    write("leipzig-counts.tsv.xz", counts(args.strings))


if __name__ == "__main__":
    sys.exit(main())
