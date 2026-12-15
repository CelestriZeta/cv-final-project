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


def tone(rgb, i):
    """Photometric shift without changes to the pixel grid."""
    rng = np.random.default_rng(810000+i)
    gamma = rng.uniform(.75, 1.35)
    table = np.rint(255*(np.arange(256)/255)**gamma).astype(np.uint8)
    return cv2.LUT(rgb, table)


def sharpen(rgb, i):
    """Simulate a cropped, sharpened and recompressed upload."""
    rng = np.random.default_rng(820000+i)
    side = int(rng.integers(340, 490))
    u, v = rng.integers(0, 513-side, size=2)
    roi = rgb[u:u+side, v:v+side, ::-1]
    sharp = cv2.addWeighted(roi, 1.5, cv2.GaussianBlur(roi, (5, 5), 1), -.5, 0)
    ok, buf = cv2.imencode(".jpg", sharp, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 96))])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (512, 512),
                      interpolation=cv2.INTER_LANCZOS4)[:, :, ::-1]


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean", action="store_true")
    mode.add_argument("--noise", action="store_true")
    mode.add_argument("--tone", action="store_true")
    mode.add_argument("--sharpen", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--router", action="store_true")
    model.add_argument("--adaptive", action="store_true")
    model.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows = rows_by_view()["full"]
    prefix = "adaptive" if args.adaptive else "codec_router" if args.router else "ft"
    if args.detail:
        prefix = "adaptive_detail"
    bundle = torch.load(ROOT/("ft_shared.pt" if prefix == "ft" else prefix+".pt"),
                        map_location="cpu", weights_only=True)
    modes = {"clean": lambda rgb, i: rgb, "noise": noisy_jpeg, "tone": tone, "sharpen": sharpen}
    tag = next((k for k in modes if getattr(args, k)), "webp")
    audit = modes.get(tag, reencode)
    old, new = predict_zip(bundle, rows, 24, audit=audit).T
    if not np.isfinite([old, new]).all():
        raise ValueError("Non-finite scores")
    result = comparison(np.array([y for _, y in rows]), old, new)
    print(result)
    (ROOT/f"{prefix}_audit_{tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
