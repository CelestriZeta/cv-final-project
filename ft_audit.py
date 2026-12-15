"""Additional raw-image comparison: untouched or downsampled WebP validation images."""
import argparse
import json

import cv2
import numpy as np
import torch

from compact_predict import predict_zip
from confirm_fusion import comparison
from deep_features import ROOT, rows_by_view


def reencode(rgb, i):
    rng = np.random.default_rng(92812+i)
    side = int(rng.integers(256, 449))
    quality = int(rng.integers(70, 96))
    small = cv2.resize(rgb[:, :, ::-1], (side, side), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise ValueError("WebP encoding failed")
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]


def noisy_jpeg(rgb, i):
    """Unseen processing sequence, identical for both models."""
    rng = np.random.default_rng(740000+i)
    side = int(rng.integers(280, 481))
    small = cv2.resize(rgb[:, :, ::-1], (side, side), interpolation=cv2.INTER_LANCZOS4)
    noisy = np.clip(small + rng.normal(0, 2, small.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (512, 512),
                      interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean", action="store_true")
    mode.add_argument("--noise", action="store_true")
    parser.add_argument("--router", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = rows_by_view()["full"]
    prefix = "codec_router" if args.router else "ft"
    bundle = torch.load(ROOT/("codec_router.pt" if args.router else "ft_shared.pt"),
                        map_location="cpu", weights_only=True)
    audit = (lambda rgb, i: rgb) if args.clean else noisy_jpeg if args.noise else reencode
    old, new = predict_zip(bundle, rows, 24, audit=audit).T
    if not np.isfinite([old, new]).all():
        raise ValueError("Non-finite scores")
    result = comparison(np.array([y for _, y in rows]), old, new)
    print(result)
    tag = "clean" if args.clean else "noise" if args.noise else "webp"
    (ROOT/f"{prefix}_audit_{tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
