"""Train neural heads on frozen features and compare against the texture ensemble."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from deep_features import ROOT, BACKBONES, rows_by_view
from texture_model import augmented, columns
from train_augmented import read_view

OUT = Path("outputs")
SEEDS = (42, 17, 91)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cache(view, rows, name):
    prefix = "dino_" if name == "dino" else ""
    with np.load(ROOT / f"{prefix}{view}.npz") as arrays:
        if arrays["paths"].tolist() != [p for p, _ in rows]:
            raise ValueError(f"Unexpected row order in {view}")
        return arrays[name]


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.layers = nn.Sequential(nn.Dropout(.35), nn.Linear(width, 256),
                                    nn.LayerNorm(256), nn.GELU(), nn.Dropout(.35), nn.Linear(256, 1))

    def forward(self, x):
        return self.layers(((x - self.mean) / self.scale).clamp(-6, 6)).flatten()


def fit(x, y, seed, *, tail_width=0, tail_gain=1.):
    torch.manual_seed(seed)
    model = Head(x.shape[1]).to(DEVICE)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(1e-5))
    if tail_width:
        if not 0 < tail_width < x.shape[1] or tail_gain <= 0:
            raise ValueError("Invalid feature weighting")
        model.scale[-tail_width:].div_(tail_gain)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    epochs = 10
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=DEVICE).split(256):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(x[idx]), y[idx] * .96 + .02)
            value.backward()
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def predict(model, features):
    return torch.cat([model(batch).sigmoid() for batch in features.split(512)]).cpu().numpy()


def branch(name, views):
    x = torch.from_numpy(np.concatenate([cache(k, views[k], name) for k in ("train", "mixed")])).to(DEVICE)
    y = torch.tensor([label for _, label in views["train"]]*2, device=DEVICE, dtype=torch.float32)
    scores = {}
    heads = []
    for seed in SEEDS:
        model = fit(x, y, seed)
        torch.save(model.state_dict(), ROOT / f"{name}_{seed}.pt")
        heads.append(model)
    for key, rows in views.items():
        if key in ("train", "mixed"):
            continue
        z = torch.from_numpy(cache(key, rows, name)).to(DEVICE)
        scores[key] = np.stack([predict(head, z) for head in heads])
    np.savez(ROOT / f"scores_{name}.npz", **scores)
    return scores


def texture(views):
    model = joblib.load(OUT / "augmented.joblib")
    base = augmented(pd.read_csv(OUT / "distribution.csv").set_index("path"))
    names = columns(base, "robust")
    scores = {}
    for key, rows in views.items():
        if key in ("train", "mixed"):
            continue
        if key in ("full", "test"):
            features = base.loc[[p for p, _ in rows], names]
        else:
            features = read_view(OUT, key, rows, names)
        scores[key] = model.predict_proba(features)[:, 1]
    return scores


def paired_delta(diff):
    rng = np.random.default_rng(2026)
    draws = [diff[rng.integers(len(diff), size=(100, len(diff)))].mean(axis=1) for _ in range(50)]
    return [diff.mean(), *np.quantile(np.concatenate(draws), [.025, .975])]


def report(scores, views, reference_name="texture"):
    # Average transformed versions within each image before bootstrapping.
    paths = [p for p, _ in views["full"]]
    results = {}
    for name in [reference_name, *[n for n in scores if n != reference_name]]:
        preds = scores[name]
        ok = {}
        for key, prob in preds.items():
            if key == "test":
                continue
            idx, labels = zip(*views[key])
            if not np.isfinite(prob).all():
                raise ValueError(f"Invalid scores in {key}")
            ok[key] = pd.Series((prob > .5) == np.asarray(labels), index=idx, dtype=float)
        clean = ok["full"].loc[paths].to_numpy()
        changed = pd.concat([v for k, v in ok.items() if k != "full"], axis=1).loc[paths].mean(axis=1).to_numpy()
        if not np.isfinite(changed).all():
            raise ValueError("Missing stress images")
        joint = (clean + changed) / 2
        if name == reference_name:
            reference = joint
        results[name] = {k: v.mean() for k, v in ok.items()}
        results[name].update(joint=joint.mean(), delta_ci=paired_delta(joint - reference))
        print(name, {k: round(float(v)*100, 2) for k, v in results[name].items() if k != "delta_ci"}, flush=True)
    return results


def average(items):
    return {k: np.mean([item[k] for item in items], axis=0) for k in items[0]}


def weighted_scales(texture_score, low, high):
    """Keep 40% texture, 20% 336px and 40% 504px predictions."""
    return (2 * texture_score + low + 2 * high) / 5


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cnn-only", action="store_true")
    mode.add_argument("--dino-only", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    branches = ("dino",) if args.dino_only else BACKBONES if args.cnn_only else (*BACKBONES, "dino")
    scores = {"texture": texture(views)}
    raw = {}
    for name in branches:
        raw[name] = branch(name, views)
        scores[name] = {k: a.mean(0) for k, a in raw[name].items()}
        scores["texture+"+name] = average([scores["texture"], scores[name]])
    scores["deep"] = average([scores[n] for n in branches])
    scores["fusion"] = average([scores["texture"], scores["deep"]])
    for i, seed in enumerate(SEEDS):
        deep = average([{k: arr[i] for k, arr in raw[n].items()} for n in branches])
        scores[f"fusion_{seed}"] = average([scores["texture"], deep])
    results = report(scores, views)
    tag = "dino_texture" if args.dino_only else "cnn" if args.cnn_only else "fusion"
    (ROOT / f"{tag}_report.json").write_text(json.dumps(results, indent=2))
    ids = [Path(p).name for p, _ in views["test"]]
    frame = pd.DataFrame({"image_id": ids, **{k: v["test"] for k, v in scores.items()}})
    frame.to_csv(ROOT / f"{tag}_scores.csv", index=False)
    frame[["image_id"]].assign(label=(frame.fusion > .5).astype(int)).to_csv(
        ROOT / f"{tag}_candidate.csv", index=False)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
