import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch

# Fields, scenarios, metadata directory, record directory
DATASETS = {
    "ali-ccp": (18, 3, "stats", "tfrecord"),
    "ali-mama": (16, 4, "stats_2", "threshold_2"),
}


def validate_rows(rows, fields, vocab, scenarios):
    if rows.ndim != 2 or rows.shape[1] != fields + 2 or not len(rows):
        raise ValueError(f"Expected nonempty rows with {fields} features, label and domain")
    if not np.issubdtype(rows.dtype, np.integer):
        if not np.isfinite(rows).all() or not np.equal(rows, np.floor(rows)).all():
            raise ValueError("All IDs and labels must be integral")
    x, y, d = rows[:, :-2], rows[:, -2], rows[:, -1]
    if x.min() < 0 or x.max() >= vocab:
        raise ValueError(f"Expected global feature IDs in [0, {vocab})")
    if y.min() < 0 or y.max() > 1:
        raise ValueError("Expected binary click labels")
    if d.min() < 0 or d.max() >= scenarios:
        raise ValueError(f"Expected scenario IDs in [0, {scenarios})")


def read_records(paths, fields):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("Install requirements-data.txt to read TFRecords") from exc
    tf.config.set_visible_devices([], "GPU")
    schema = {
        "feature": tf.io.FixedLenFeature([fields], tf.int64),
        "label": tf.io.FixedLenFeature([1], tf.float32),
        "domain": tf.io.FixedLenFeature([1], tf.float32),
    }
    records = tf.data.TFRecordDataset([str(p) for p in paths]).batch(16384)
    parsed = records.map(lambda batch: tf.io.parse_example(batch, schema), num_parallel_calls=2)
    for batch in parsed.prefetch(2):
        yield np.column_stack([batch[name].numpy() for name in ("feature", "label", "domain")])


class Dataset:
    def __init__(self, root, name, cache=Path("cache"), demo=False):
        self.fields, self.scenarios, stats, records = DATASETS[name]
        self.demo = demo
        self.root = Path(root) / name
        self.records = self.root / records
        self.cache = Path(cache) / name
        metadata = self.root / "vocab_size.txt"
        self.numpy = metadata.is_file() and not demo
        if demo:
            self.vocab = 256
        elif self.numpy:
            self.vocab = int(metadata.read_text())
        else:
            path = self.root / stats / "defaults.pkl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. See README.md or use --demo.")
            # Load only trusted pickle files.
            with path.open("rb") as stream:
                counts = pickle.load(stream)
            if len(counts) != self.fields:
                raise ValueError(f"Expected {self.fields} fields in {path}")
            self.vocab = sum(int(n) + 1 for n in counts.values())
        if not 1 <= self.vocab <= 2**31:
            raise ValueError("Feature IDs must fit in signed int32")

    def split(self, split):
        if self.demo:
            rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
            size = 96 if split == "train" else 48
            rows = rng.integers(self.vocab, size=(size, self.fields + 2), dtype=np.int32)
            rows[:, -2] = (np.arange(size) // self.scenarios) % 2
            rows[:, -1] = np.arange(size) % self.scenarios
            return rows
        if self.numpy:
            rows = np.load(self.root / f"{split}.npy", mmap_mode="r", allow_pickle=False)
            if not len(rows):
                raise ValueError(f"Empty split: {split}")
            for i in range(0, len(rows), 65536):
                validate_rows(rows[i : i + 65536], self.fields, self.vocab, self.scenarios)
            return rows

        files = sorted(self.records.glob(f"{split}*.tfrecord"))
        if not files:
            raise FileNotFoundError(f"Missing {split}*.tfrecord under {self.records}")
        sources = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        key = hashlib.sha256(json.dumps([sources, self.vocab, self.fields]).encode()).hexdigest()
        self.cache.mkdir(parents=True, exist_ok=True)
        dest = self.cache / f"{split}-{key[:16]}.bin"
        if not dest.exists():
            print(f"Reading {split} records into {dest}", flush=True)
            with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
                tmp = Path(f.name)
            try:
                with tmp.open("wb") as out:
                    for rows in read_records(files, self.fields):
                        validate_rows(rows, self.fields, self.vocab, self.scenarios)
                        rows.astype(np.int32).tofile(out)
                    if not out.tell():
                        raise ValueError(f"Empty split: {split}")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        return np.memmap(dest, dtype=np.int32, mode="r").reshape(-1, self.fields + 2)


def batch_count(size, batch):
    # Merge a singleton batch for BatchNorm.
    full, remainder = divmod(size, batch)
    return full + int(remainder > 1 or full == 0)


def batches(data, batch, device, shuffle_seed=None):
    order = None
    if shuffle_seed is not None:
        generator = torch.Generator(device=device).manual_seed(shuffle_seed)
        order = torch.randperm(len(data), generator=generator, device=device).cpu()
    steps = batch_count(len(data), batch)
    for step in range(steps):
        stop = len(data) if step == steps - 1 else (step + 1) * batch
        idx = slice(step * batch, stop)
        if order is not None:
            idx = order[idx]
        rows = torch.tensor(data[idx], dtype=torch.long, device=device)
        yield idx, rows[:, :-2], rows[:, -2].float(), rows[:, -1]
