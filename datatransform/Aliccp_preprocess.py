"""Encode already joined, single-valued AliCCP CSV splits as NumPy arrays."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

FIELDS = "101 121 122 124 125 126 127 128 129 205 206 207 216 508 509 702 853 301".split()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        indices = [header.index(name) for name in FIELDS + ["click", "domain"]]
        for row in reader:
            yield [row[i] for i in indices]


def convert(source, output, min_count):
    if min_count < 1:
        raise ValueError("min_count must be positive")
    counts = [Counter() for _ in FIELDS]
    for row in rows(source / "train.csv"):
        for count, value in zip(counts, row):
            if value:
                count[value] += 1
    # Reserve one unknown ID per field.
    maps, defaults = [], []
    offset = 0
    for count in counts:
        values = sorted(v for v, n in count.items() if n >= min_count)
        maps.append({value: offset + i for i, value in enumerate(values)})
        defaults.append(offset + len(values))
        offset += len(values) + 1
    del counts
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = source / f"{split}.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            size = sum(1 for _ in csv.reader(f)) - 1
        if size < 1:
            raise ValueError(f"No data in {path}")
        result = np.lib.format.open_memmap(
            output / f"{split}.npy", mode="w+", dtype=np.int32, shape=(size, len(FIELDS) + 2)
        )
        for i, row in enumerate(rows(path)):
            y, domain = map(int, row[-2:])
            if y not in (0, 1) or domain not in (0, 1, 2):
                raise ValueError(f"Invalid click or domain at {path} row {i+2}")
            encoded = [
                vocab.get(value, default) for vocab, default, value in zip(maps, defaults, row)
            ]
            result[i] = encoded + [y, domain]
        result.flush()
        del result
        print(f"Encoded {size:,} rows from {path}")
    (output / "vocab_size.txt").write_text(f"{offset}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/ali-ccp/joined"))
    parser.add_argument("--output", type=Path, default=Path("data/ali-ccp"))
    parser.add_argument("--min-count", type=int, default=1)
    args = parser.parse_args()
    convert(args.source, args.output, args.min_count)
