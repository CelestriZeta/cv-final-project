"""Compact 420 token cache for tuning individual pretrained blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from ai_detection.data import DATA_DIR
from deep_features import ROOT, decode, encoders, rows_by_view
from fusion import DEVICE

CACHE = ROOT / "tokens420"


def sample(hidden):
    # Keep CLS and the centre of every 3x3 cell on the 30x30 patch grid.
    if hidden.shape[1] != 901:
        raise ValueError("Expected 420px input")
    grid = hidden[:, 1:].reshape(len(hidden), 30, 30, -1)
    return torch.cat([hidden[:, :1], grid[:, 1::3, 1::3].flatten(1, 2)], 1)


def load_tokens(block, key, rows):
    path = CACHE / f"b{block}_{key}.npy"
    expected = [p for p, _ in rows]
    if np.load(path.with_suffix(".paths.npy")).tolist() != expected:
        raise ValueError(f"Stale paths for {path}")
    data = np.load(path, mmap_mode="r")
    if data.shape != (len(rows), 101, 768) or data.dtype != np.float16:
        raise ValueError(f"Invalid cache {path}")
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", nargs="+")
    parser.add_argument("--blocks", nargs="+", type=int, default=[6, 12], choices=[6, 12])
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    net = encoders(True, True)["dino"].to(DEVICE).eval()
    mean = torch.tensor([.485, .456, .406], device=DEVICE)
    std = torch.tensor([.229, .224, .225], device=DEVICE)
    views = rows_by_view()
    views.pop("test")
    views = {"train": views["train"], "mixed": views["mixed"], "extra": views["train"], **views}
    if args.views and "soft" in args.views:
        views["soft"] = views["train"]
    views["webp"] = views["median"] = views["full"]
    with ZipFile(DATA_DIR / "train.zip") as archive, ThreadPoolExecutor(6) as pool:
        for key, rows in views.items():
            if args.views and key not in args.views:
                continue
            dests = {}
            for block in args.blocks:
                path = CACHE / f"b{block}_{key}.npy"
                if path.exists():
                    load_tokens(block, key, rows)
                else:
                    dests[block] = path
            if not dests:
                continue
            buffers = {b: np.empty((len(rows), 101, 768), np.float16) for b in dests}
            for start in range(0, len(rows), 24):
                jobs = [(archive.read(p), key, i, 420) for i, (p, _) in enumerate(rows[start:start+24], start)]
                images = torch.from_numpy(np.stack(list(pool.map(decode, jobs)))).to(DEVICE)
                x = ((images/255.-mean)/std).permute(0, 3, 1, 2)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    states = net(pixel_values=x, output_hidden_states=True).hidden_states
                    for block, buf in buffers.items():
                        buf[start:start+len(x)] = sample(states[block-1]).half().cpu().numpy()
                del states
                if start % 1200 == 0:
                    print(key, start, len(rows), flush=True)
            for block, path in dests.items():
                data = buffers[block]
                if not np.isfinite(data).all():
                    raise ValueError(path)
                np.save(path.with_suffix(".paths.npy"), [p for p, _ in rows])
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, data)
                tmp.replace(path)
            print("saved", key, flush=True)


if __name__ == "__main__":
    main()
