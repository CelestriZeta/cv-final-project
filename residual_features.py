"""Measure local colour and spatial correlations after removing low frequencies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ai_detection.data import DATA_DIR
from deep_features import ROOT, decode, rows_by_view
from fusion import DEVICE


def describe(x):
    # Luma, two opponent channels and RGB. Remove contrast as a nuisance.
    r, g, b = x.unbind(1)
    x = torch.cat([x, torch.stack([.299*r+.587*g+.114*b, r-g, b-g], 1)], 1)
    h = (x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False))
    h = h / (1 + F.avg_pool2d(h.square(), 7, 1, 3, count_include_pad=False)).sqrt()
    h = h[:, :, 4:-4, 4:-4].contiguous()
    def pool(z):
        return z.mean((2, 3))
    parts = [pool(h.abs()), pool(h.square()), pool(h**3), pool(h**4)]
    for a in (h, h.abs()):
        flat = a.flatten(2)
        parts.append((flat @ flat.transpose(1, 2)).flatten(1)/flat.shape[-1])
        for lag in (1, 2, 3, 4, 6, 8, 12, 16):
            parts.extend([pool(a[:, :, lag:] * a[:, :, :-lag]),
                          pool(a[:, :, :, lag:] * a[:, :, :, :-lag])])
        for period in (2, 4, 8):
            phases = F.pixel_unshuffle(a, period).flatten(2).mean(2).reshape(len(a), 6, -1)
            parts.append(phases.std(2))
    return torch.cat(parts, 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    views = rows_by_view()
    if args.views and "codec" in args.views:
        views["codec"] = views["train"]
    if args.views and "extra" in args.views:
        views["extra"] = views["train"]
    if args.views and "soft" in args.views:
        views["soft"] = views["train"]
    views["webp"] = views["full"]
    if args.views and "median" in args.views:
        views["median"] = views["full"]
    with ThreadPoolExecutor(6) as pool:
        for key, rows in views.items():
            if args.views and key not in args.views:
                continue
            path = ROOT / f"residual_{key}.npz"
            paths = [p for p, _ in rows]
            if path.exists():
                with np.load(path) as data:
                    if data["paths"].tolist() != paths:
                        raise ValueError(f"Stale cache {path}")
                continue
            values = []
            with ZipFile(DATA_DIR / ("test.zip" if key == "test" else "train.zip")) as archive:
                for i in range(0, len(rows), 32):
                    jobs = [(archive.read(p), key, j, 512) for j, p in enumerate(paths[i:i+32], i)]
                    x = torch.from_numpy(np.stack(list(pool.map(decode, jobs)))).to(DEVICE)
                    x = x.permute(0, 3, 1, 2).contiguous().float()
                    values.append(torch.cat([describe(x), describe(F.avg_pool2d(x, 2))], 1).cpu().numpy())
                    if i % 1600 == 0:
                        print(key, i, flush=True)
            data = np.concatenate(values)
            if not np.isfinite(data).all():
                raise ValueError(key)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, paths=paths, residual=data)
            tmp.replace(path)


if __name__ == "__main__":
    main()
