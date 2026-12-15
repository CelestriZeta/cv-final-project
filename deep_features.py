"""Cache frozen ImageNet feature statistics for paired fusion experiments."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

from ai_detection.data import DATA_DIR
from ai_detection.split import load_split
from stress import paired_rows, transform

ROOT = Path("outputs/fusion")
BACKBONES = ("convnext", "resnet")


def rows_by_view():
    train, val = load_split()
    with (DATA_DIR / "sample_submission.csv").open() as file:
        test = [("dataset/test/" + r["image_id"], None) for r in csv.DictReader(file)]
    return {"train": train, "mixed": train, "full": val,
            **{k: paired_rows(val) for k in ("jpeg", "resize", "blur")},
            **{k: paired_rows(val, True) for k in ("chain", "double")}, "test": test}


def encoders(dino, base=False):
    if dino:
        from transformers import Dinov2Model
        folder = Path("checkpoints/dinov2-base" if base else "checkpoints/dinov2-small")
        expected = ("d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841" if base else
                    "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1")
        digest = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("Unexpected DINOv2 weights")
        return {"dino": Dinov2Model.from_pretrained(str(folder), local_files_only=True)}
    conv = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    return {"convnext": nn.Sequential(*[conv.features[i:i+2] for i in range(0, 8, 2)]),
            "resnet": nn.Sequential(nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1),
                                    res.layer2, res.layer3, res.layer4)}


def pool(net, x):
    parts = []
    for layer in net:
        x = layer(x)
        var, mean = torch.var_mean(x.float(), dim=(-2, -1), correction=0)
        parts.extend([mean, (var + 1e-6).sqrt()])
    return torch.cat(parts, dim=1)


def spatial_rms(patches, side):
    """RMS of horizontal and vertical token differences, excluding CLS."""
    grid = patches.reshape(len(patches), side, side, -1)
    dx = torch.diff(grid, dim=2).square().mean((1, 2))
    dy = torch.diff(grid, dim=1).square().mean((1, 2))
    return ((dx+dy)*.5 + 1e-6).sqrt()


def tokens(net, x, spatial=False):
    states = net(pixel_values=x, output_hidden_states=True).hidden_states
    return pool_states(states, spatial, x.shape[-1]//14 if spatial else None)


def pool_states(states, spatial=False, side=None):
    parts = []
    for layer in (3, 6, 9, 12):
        h = states[layer].float()
        var, mean = torch.var_mean(h[:, 1:], dim=1, correction=0)
        parts.extend([h[:, 0], mean, (var + 1e-6).sqrt()])
        if spatial:
            parts.append(spatial_rms(h[:, 1:], side))
    return torch.cat(parts, dim=1)


def extra_op(i):
    return int(np.random.default_rng(81000+i).integers(4))


def extra_view(img, i):
    """Independent training view with blur, JPEG and repeated resampling."""
    op = extra_op(i)
    if op == 0:
        return transform(img, "mixed", 81000+i)
    if op == 1:
        return transform(img, "jpeg", 81000+i)
    if op == 2:
        return transform(img, "blur", 81000+i)
    return transform(transform(img, "jpeg", 81000+i), "mixed", 171000+i)


def soft_view(img, i):
    """Vary smoothness without blurring all boundaries or relying on JPEG alone."""
    rng = np.random.default_rng(340000+i)
    size = int(rng.integers(384, 513))
    top, left = rng.integers(0, 513-size, size=2)
    region = img[top:top+size, left:left+size]
    img = cv2.resize(region, (512, 512), interpolation=cv2.INTER_CUBIC)
    img = cv2.bilateralFilter(img, 5, float(rng.uniform(4, 25)), 2.)
    return transform(img, "mixed", 450000+i) if rng.random() < .5 else img


def codec_view(img, i):
    """Random training-only WebP round trip with varied resampling kernels."""
    rng = np.random.default_rng(620000+i)
    side = int(rng.integers(224, 513))
    quality = int(rng.integers(60, 99))
    down = int(rng.choice([cv2.INTER_AREA, cv2.INTER_CUBIC]))
    up = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    small = cv2.resize(img, (side, side), interpolation=down)
    ok, buf = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise ValueError("WebP encoding failed")
    return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (512, 512), interpolation=up)


def detail_view(img, i):
    """Vary edge strength and sensor noise before encoding a training image."""
    rng = np.random.default_rng(960000+i)
    side = int(rng.integers(240, 505))
    small = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    gain = float(rng.uniform(.15, 1.1))
    blur = cv2.GaussianBlur(small, (5, 5), float(rng.uniform(.6, 1.6)))
    small = cv2.addWeighted(small, 1+gain, blur, -gain, 0)
    if rng.random() < .6:
        noise = rng.normal(0., rng.uniform(.5, 4.), small.shape).astype(np.float32)
        small = np.clip(small+noise, 0, 255).astype(np.uint8)
    encoded = transform(small, "jpeg", 970000+i)
    interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    return cv2.resize(encoded, (512, 512), interpolation=interp)


def decode(item, crop=False):
    raw, view, i, size = item
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if view == "detail":
        img = detail_view(img, i)
    elif view == "codec":
        img = codec_view(img, i)
    elif view == "soft":
        img = soft_view(img, i)
    elif view == "extra":
        img = extra_view(img, i)
    elif view not in ("train", "full", "test"):
        img = transform(img, view, i+42 if view == "mixed" else None)
    if crop:
        h, w = img.shape[:2]
        if min(h, w) < size:
            raise ValueError("Input is smaller than the requested crop")
        top, left = (h-size)//2, (w-size)//2
        return img[top:top+size, left:left+size, ::-1]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dino", action="store_true")
    parser.add_argument("--base", action="store_true", help="Use DINOv2-Base with separate caches")
    parser.add_argument("--crop", action="store_true", help="Center crop without interpolation")
    parser.add_argument("--flip", action="store_true", help="Cache horizontal flips separately")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--size", type=int, choices=(224, 336, 420, 504), default=224)
    parser.add_argument("--spatial", action="store_true", help="Include patch-neighbour RMS differences")
    parser.add_argument("--views", nargs="+", help="Limit extraction to named views")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dino = args.dino or args.base
    if args.spatial and not args.dino:
        parser.error("--spatial requires --dino or --base")
    nets = encoders(args.dino, args.base)
    for net in nets.values():
        net.eval().to(device)
        if not args.dino:
            net.to(memory_format=torch.channels_last)
    mean = torch.tensor([.485, .456, .406], device=device)
    std = torch.tensor([.229, .224, .225], device=device)
    views = rows_by_view()
    if args.views and "detail" in args.views:
        views["detail"] = views["train"]
    if args.views and "codec" in args.views:
        views["codec"] = views["train"]
    if args.views and "extra" in args.views:
        views["extra"] = views["train"]
    if args.views and "soft" in args.views:
        views["soft"] = views["train"]
    if args.views and "webp" in args.views:
        views["webp"] = views["full"]
    if args.views and "median" in args.views:
        views["median"] = views["full"]
    with ThreadPoolExecutor(6) as workers:
        for view, rows in views.items():
            if args.views and view not in args.views:
                continue
            prefix = ("dino_" if args.dino else "") + ("flip_" if args.flip else "")
            if args.crop:
                prefix += "crop_"
            if args.base:
                prefix += "base_"
            if args.spatial:
                prefix += "spatial_"
            if args.size != 224:
                prefix += f"{args.size}_"
            dest = ROOT / (prefix + view + ".npz")
            paths = [p for p, _ in rows]
            if dest.exists():
                with np.load(dest) as cache:
                    if cache["paths"].tolist() != paths:
                        raise ValueError(f"Stale cache {dest}")
                continue
            results = {name: [] for name in nets}
            with ZipFile(DATA_DIR / ("test.zip" if view == "test" else "train.zip")) as archive:
                for start in range(0, len(paths), args.batch_size):
                    jobs = [(archive.read(p), view, i, args.size)
                            for i, p in enumerate(paths[start:start+args.batch_size], start)]
                    images = np.stack(list(workers.map(lambda job: decode(job, args.crop), jobs)))
                    x = torch.from_numpy(images).to(device)
                    x = ((x / 255. - mean) / std).permute(0, 3, 1, 2)
                    if args.flip:
                        x = x.flip(3)
                    with torch.autocast(device, enabled=device == "cuda"):
                        for name, net in nets.items():
                            z = tokens(net, x, args.spatial) if args.dino else pool(net, x)
                            results[name].append(z.cpu().numpy())
                    if start % 1280 == 0:
                        print(view, start, len(paths), flush=True)
            arrays = {name: np.concatenate(values) for name, values in results.items()}
            if not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError(view)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, paths=paths, **arrays)
            tmp.replace(dest)
            print("Saved", view, flush=True)


if __name__ == "__main__":
    main()
