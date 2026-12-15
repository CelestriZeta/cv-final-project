"""Retrain the reference head of Compact LoRA on extra training views."""
import argparse
import json

import numpy as np
import torch

from compact_fusion import features
from confirm_fusion import comparison
from deep_features import rows_by_view
from domain_probe import read, summarize
from ft_review import fold_scores, name
from fusion import DEVICE, ROOT, Head, fit, predict, report

VIEWS = ("train", "mixed", "extra", "codec", "soft")


def inputs(key, rows):
    x = np.concatenate([features(key, rows, "aug420"), read("residual", key, rows)], 1)
    return torch.from_numpy(x).to(DEVICE)


def train_head(x, y, mask, count, seed):
    # Keep all views together. Only the selected fold contributes to normalization.
    idx = torch.as_tensor(np.flatnonzero(mask), device=x.device)
    data = x[:count].index_select(1, idx).flatten(0, 1)
    return fit(data, y[idx].repeat(count), seed)


def combine(ref, tuned):
    if ref.shape != tuned.shape or not np.isfinite([ref, tuned]).all():
        raise ValueError("Invalid paired scores")
    return (ref.astype(np.float32) + tuned.astype(np.float32)) / 2


def folds(rows, x, y, args):
    labels = y.cpu().numpy()
    for tag in args.tags:
        fold, groups, old, tuned = fold_scores(rows, tag, args.seed)
        scores = {"lora": combine(old, tuned)}
        for count in args.counts:
            ref = np.full_like(old, np.nan)
            for i in range(4):
                model = train_head(x, y, fold != i, count, args.seed)
                val = x[:2, fold == i].flatten(0, 1)
                ref[:, fold == i] = predict(model, val).reshape(2, -1)
            scores[f"views{count}"] = combine(ref, tuned)
        results = summarize(scores, labels, fold, groups, tag, "lora")
        path = ROOT / f"codec_{args.seed}_{tag}_{'-'.join(map(str, args.counts))}.json"
        path.write_text(json.dumps(results, indent=2))


def fixed(views, x, y, count):
    bundle = torch.load(ROOT / "ft_shared.pt", map_location="cpu", weights_only=True)
    ref = Head(x.shape[-1]).to(DEVICE)
    ref.load_state_dict(bundle["reference"])
    ref.eval()
    model = train_head(x, y, np.ones(len(y), bool), count, 42)
    scores = {"lora": {}, "candidate": {}}
    extra = {}
    with np.load(ROOT / f"{name(42)}_fixed.npz") as tuned:
        for key in tuned.files:
            rows = views["full"] if key in ("webp", "median") else views[key]
            z = inputs(key, rows)
            old, new = [combine(predict(m, z), tuned[key]) for m in (ref, model)]
            if key in ("webp", "median"):
                extra[key] = comparison(np.array([v for _, v in rows]), old, new)
                print(key, extra[key], flush=True)
            else:
                scores["lora"][key], scores["candidate"][key] = old, new
    result = report(scores, views, reference_name="lora")
    result.update(extra)
    bundle["mode"] = f"codec{count}"
    bundle["reference"] = model.cpu().state_dict()
    torch.save(bundle, ROOT / f"codec{count}.pt")
    (ROOT / f"codec{count}_fixed.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", nargs="+", type=int, choices=(4, 5), default=[4, 5])
    parser.add_argument("--seed", type=int, choices=(42, 17, 91), default=42)
    parser.add_argument("--tags", nargs="+", choices=("smooth", "visual", "texture"), default=["smooth"])
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    if args.seed != 42 and (args.fixed or args.tags != ["smooth"]):
        parser.error("Only smooth folds have matching alternate-seed LoRA scores")
    views = rows_by_view()
    rows = views["train"]
    y = torch.tensor([v for _, v in rows], dtype=torch.float32, device=DEVICE)
    x = torch.stack([inputs(k, rows) for k in VIEWS[:max(args.counts)]])
    if args.fixed:
        for count in args.counts:
            fixed(views, x, y, count)
    else:
        folds(rows, x, y, args)


if __name__ == "__main__":
    main()
