"""Audit pixel distributions and cache image-only texture descriptors."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from ai_detection.data import DATA_DIR
from ai_detection.split import load_split


def features(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    result = dict(kb=len(raw)/1024, brightness=gray.mean(), contrast=gray.std(),
                  saturation=cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    for size in (512, 224):
        a = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        dx = np.abs(np.diff(a, axis=1))
        result[f"edge{size}"] = dx.mean()
        result[f"block{size}"] = dx[:, 7::8].mean() / (dx.mean()+1e-6)
        residual = a - cv2.GaussianBlur(a, (5, 5), 1)
        result[f"high{size}"] = np.abs(residual).mean()
        result[f"flat{size}"] = (dx == 0).mean()
        for channel, plane in enumerate((a, *cv2.split(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)))):
            plane = plane.astype(np.float32)
            for order in (1, 2, 3):
                d = np.abs(np.diff(plane, n=order, axis=1))
                key = f"s{size}c{channel}d{order}"
                result[key+"mean"] = d.mean()
                result[key+"std"] = d.std()
                for t in (0, 1, 3, 7, 15):
                    result[key+f"le{t}"] = (d <= t).mean()
    return result


def main():
    cv2.setNumThreads(1)
    train, val = load_split()
    with (DATA_DIR / "sample_submission.csv").open() as f:
        test = [("dataset/test/"+r["image_id"], "") for r in csv.DictReader(f)]
    out = Path("outputs/distribution.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f, ThreadPoolExecutor(6) as pool:
        writer = None
        for group, rows in [("test", test), ("val", val), ("train", train)]:
            with ZipFile(DATA_DIR / ("test.zip" if group == "test" else "train.zip")) as z:
                for start in range(0, len(rows), 128):
                    batch = rows[start:start+128]
                    for (path, y), stats in zip(batch, pool.map(features, (z.read(p) for p, _ in batch))):
                        if writer is None:
                            writer = csv.writer(f)
                            writer.writerow(["split", "path", "label", *stats])
                        writer.writerow([group, path, y, *stats.values()])
                    f.flush()
            print(group, len(rows), flush=True)


if __name__ == "__main__":
    main()
