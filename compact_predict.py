"""Predict from the competition ZIP with one encoder, no feature caches or legacy models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ai_detection.data import DATA_DIR
from compact_fusion import restore
from deep_features import decode, encoders, tokens
from fusion import DEVICE
from kernel_probe import export_candidate
from residual_features import describe


@torch.inference_mode()
def predict_zip(bundle, rows, batch):
    if bundle["mode"] == "late":
        raise ValueError("Late fusion is a diagnostic and needs separate heads")
    models = restore(bundle)
    net = encoders(True, base=True)["dino"].to(DEVICE).eval()
    mean = torch.tensor([.485, .456, .406], device=DEVICE)
    std = torch.tensor([.229, .224, .225], device=DEVICE)
    size = 336 if bundle["variant"] in ("336", "aug") else 420
    def prepare(raw):
        rgb = decode((raw, "test", 0, 512))
        small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        return rgb, small
    scores = []
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    begin = perf_counter()
    with ZipFile(DATA_DIR / "test.zip") as archive, ThreadPoolExecutor(6) as workers:
        for start in range(0, len(rows), batch):
            inputs = [archive.read(p) for p, _ in rows[start:start+batch]]
            full, resized = zip(*workers.map(prepare, inputs))
            x = torch.from_numpy(np.stack(full)).to(DEVICE).permute(0, 3, 1, 2).contiguous().float()
            residual = torch.cat([describe(x), describe(F.avg_pool2d(x, 2))], 1)
            z = torch.from_numpy(np.stack(resized)).to(DEVICE)
            z = ((z/255.-mean)/std).permute(0, 3, 1, 2)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                visual = tokens(net, z, spatial=bundle["variant"] == "spatial")
            inputs = torch.cat([visual, residual], 1)
            scores.append(torch.stack([m(inputs).sigmoid() for m in models]).mean(0).cpu().numpy())
    print(f"Decoded and scored {len(rows)} images in {perf_counter()-begin:.2f}s excluding weight loading")
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    cv2.setNumThreads(1)
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    rows = [("dataset/test/"+p, None) for p in template.image_id]
    prob = predict_zip(bundle, rows, args.batch)
    tag = f"compact_{bundle['variant']}_{bundle['mode']}_{len(bundle['seeds'])}"
    export_candidate(rows, prob, tag, args.verify)


if __name__ == "__main__":
    main()
