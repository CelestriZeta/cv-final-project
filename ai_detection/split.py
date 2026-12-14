"""Build a deterministic group-aware split from the training archive."""
import csv
import hashlib
import io
import json
import random
from collections import Counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .data import DATA_DIR


def fingerprint(raw):
    with Image.open(io.BytesIO(raw)) as image:
        gray = image.convert("L")
        h = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
        v = np.asarray(gray.resize((8, 9), Image.Resampling.LANCZOS))
    bits = np.concatenate([(h[:, 1:] > h[:, :-1]).ravel(), (v[1:] > v[:-1]).ravel()])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def partition(labels, hashes, seed=42):
    # Connect all pairs within four bits, including transitive matches.
    parent = list(range(len(labels)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, code in enumerate(hashes):
        for j in range(i):
            if (code ^ hashes[j]).bit_count() <= 4:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(labels)):
        groups.setdefault(root(i), []).append(i)
    order = list(groups.values())
    random.Random(seed).shuffle(order)
    remaining = {c: labels.count(c) // 5 for c in (0, 1)}
    val = set()
    for group in order:
        counts = Counter(labels[i] for i in group)
        if all(n <= remaining[c] for c, n in counts.items()):
            val.update(group)
            for c, n in counts.items():
                remaining[c] -= n
    if any(remaining.values()):
        raise ValueError("Cannot balance grouped validation set")
    return val, len(groups)


def load_split():
    labels_file = DATA_DIR / "train_labels.csv"
    archive = DATA_DIR / "train.zip"
    with labels_file.open(encoding="utf-8-sig", newline="") as file:
        rows = [(r["image_path"], int(r["label"])) for r in csv.DictReader(file)]
    paths, labels = zip(*rows)
    if len(set(paths)) != 8000 or Counter(labels) != {0: 4000, 1: 4000}:
        raise ValueError("Expected 8000 unique paths and 4000 labels per class")
    cache = DATA_DIR / "split-dhash-v1-42.json"
    with ZipFile(archive) as z:
        digest = hashlib.sha256(labels_file.read_bytes())
        for path in paths:
            digest.update(z.getinfo(path).CRC.to_bytes(4, "big"))
        key = digest.hexdigest()
        info = json.loads(cache.read_text()) if cache.exists() else {}
        if info.get("key") != key:
            print("Computing image fingerprints (once)...", flush=True)
            hashes = []
            for i, path in enumerate(paths, 1):
                hashes.append(fingerprint(z.read(path)))
                if i % 1000 == 0:
                    print(i, flush=True)
            val, count = partition(labels, hashes)
            info = dict(key=key, groups=count, validation=sorted(val))
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(info))
            tmp.replace(cache)
    val = set(info["validation"])
    train = [r for i, r in enumerate(rows) if i not in val]
    valid = [r for i, r in enumerate(rows) if i in val]
    if Counter(y for _, y in valid) != {0: 800, 1: 800}:
        raise ValueError(f"Invalid split, rebuild {cache}")
    print(f"Groups: {info['groups']}, train: {len(train)}, valid: {len(valid)}")
    return train, valid


if __name__ == "__main__":
    load_split()
