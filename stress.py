"""Paired corruption audit and training feature extraction, using train.zip only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from ai_detection.data import DATA_DIR
from ai_detection.split import load_split
from texture_model import augmented, columns


def transform(image, kind, seed=None):
    rng = np.random.default_rng(seed)
    if kind == "median":
        return cv2.medianBlur(image, 3)
    if kind == "webp":
        small = cv2.resize(image, (352, 352), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, 80])
        if not ok:
            raise ValueError("WebP encoding failed")
        return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (512, 512), interpolation=cv2.INTER_CUBIC)
    if kind == "mixed":
        size = int(rng.integers(224, 481))
        down = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
        if rng.random() < .5:
            down = transform(down, "jpeg", seed+100000)
            return cv2.resize(down, (512, 512), interpolation=interp)
        up = cv2.resize(down, (512, 512), interpolation=interp)
        return transform(up, "jpeg", seed+100000)
    if kind == "double":
        first = transform(image, "jpeg")
        small = cv2.resize(first, (352, 352), interpolation=cv2.INTER_LINEAR)
        second = transform(small, "jpeg")
        return cv2.resize(second, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    if kind == "chain":
        small = cv2.resize(image, (384, 384), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (512, 512),
                          interpolation=cv2.INTER_LINEAR)
    if kind == "jpeg":
        quality = 85 if seed is None else int(rng.integers(65, 99))
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if kind == "resize":
        size = 320 if seed is None else int(rng.integers(256, 481))
        small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
    if kind == "blur":
        sigma = .8 if seed is None else float(rng.uniform(.4, 1.3))
        return cv2.GaussianBlur(image, (7, 7), sigma)
    if kind == "clean":
        return image
    raise ValueError(kind)


def extract(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    result = {}
    for size in (512, 224):
        planes = [cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)]
        planes.extend(cv2.split(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)))
        for c, plane in enumerate(planes):
            d = plane.astype(np.float32)
            for order in (1, 2, 3):
                d = cv2.subtract(d[:, 1:], d[:, :-1])
                a = cv2.absdiff(d, 0)
                k = f"s{size}c{c}d{order}"
                mean, std = cv2.meanStdDev(a)
                result[k+"mean"] = mean.item()
                result[k+"std"] = std.item()
                for t in (0, 1, 3, 7, 15):
                    result[k+f"le{t}"] = 1 - cv2.countNonZero(cv2.compare(a, t, cv2.CMP_GT)) / a.size
    return result


def process(item):
    raw, kind, seed = item
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return extract(transform(img, kind, seed))


def build(rows, group, kinds):
    with ZipFile(DATA_DIR / "train.zip") as archive, ThreadPoolExecutor(6) as pool:
        results = []
        for start in range(0, len(rows), 96):
            batch = rows[start:start+96]
            jobs = [(archive.read(p), kinds[i], i+42 if group in ("aug", "mixed") else None)
                    for i, (p, _) in enumerate(batch, start)]
            results.extend(pool.map(process, jobs))
        frame = augmented(pd.DataFrame(results))
        frame = frame[columns(frame, "robust")].copy()
        frame.insert(0, "path", [p for p, _ in rows])
        frame.to_csv(f"outputs/stress_{group}.csv", index=False)
        print(group, len(frame), flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--augment", action="store_true")
    group.add_argument("--chain", action="store_true")
    group.add_argument("--mixed", action="store_true")
    group.add_argument("--webp", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    Path("outputs").mkdir(exist_ok=True)
    train, val = load_split()
    rng = np.random.default_rng(42)
    kinds = ("jpeg", "resize", "blur")
    if args.webp:
        build(val, "webp", ["webp"]*len(val))
    elif args.augment:
        build(train, "aug", rng.choice(kinds, len(train)))
    elif args.mixed:
        build(train, "mixed", ["mixed"]*len(train))
        rows = paired_rows(val, held_out=True)
        build(rows, "double", ["double"]*len(rows))
    elif args.chain:
        rows = paired_rows(val, held_out=True)
        build(rows, "chain", ["chain"]*len(rows))
    else:
        rows = paired_rows(val)
        for kind in kinds:
            build(rows, kind, [kind]*len(rows))


def paired_rows(val, held_out=False):
    rows = []
    for c in (0, 1):
        group = [r for r in val if r[1] == c]
        rows.extend(group[200:] if held_out else group[:200])
    return rows


if __name__ == "__main__":
    main()
