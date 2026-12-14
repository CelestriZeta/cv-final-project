"""Paired local comparisons against the 224-pixel DINOv2 + texture baseline."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ai_detection.data import DATA_DIR
from confirm_fusion import comparison
from fusion import DEVICE, ROOT, SEEDS, Head, average, cache, fit, predict, report, rows_by_view, texture


def heads(views, prefix, refit):
    if refit:
        x = np.concatenate([cache(prefix+k, views[k], "dino") for k in ("train", "mixed")])
        x = torch.from_numpy(x).to(DEVICE)
        y = torch.tensor([label for _, label in views["train"]]*2, device=DEVICE, dtype=torch.float32)
        for seed in SEEDS:
            head = fit(x, y, seed)
            torch.save(head.state_dict(), ROOT / f"dino_{prefix}{seed}.pt")
    models = []
    for seed in SEEDS:
        state = torch.load(ROOT / f"dino_{prefix}{seed}.pt", map_location="cpu", weights_only=True)
        head = Head(len(state["mean"]))
        head.load_state_dict(state)
        models.append(head.to(DEVICE).eval())
    return models


def infer(models, views, prefix):
    result = {}
    for key, rows in views.items():
        if key in ("train", "mixed"):
            continue
        z = torch.from_numpy(cache(prefix + key, rows, "dino")).to(DEVICE)
        result[key] = np.stack([predict(h, z) for h in models])
    return result


def reduce_heads(scores):
    return {k: v.mean(0) for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--flip-only", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    trees = texture(views)
    low = heads(views, "", False)
    original = infer(low, views, "")
    normal = reduce_heads(original)
    flipped = reduce_heads(infer(low, views, "flip_"))
    scores = {"previous": average([trees, normal]),
              "flip": average([trees, average([normal, flipped])])}
    if not args.flip_only:
        high = infer(heads(views, "336_", not args.reload), views, "336_")
        large = reduce_heads(high)
        scores["high"] = average([trees, large])
        scores["two_sizes"] = average([trees, normal, large])
        for i, seed in enumerate(SEEDS):
            scores[f"high_{seed}"] = average([trees, {k: a[i] for k, a in high.items()}])
            scores[f"two_sizes_{seed}"] = average([trees, {k: a[i] for k, a in original.items()},
                                                   {k: a[i] for k, a in high.items()}])
    results = report(scores, views, reference_name="previous")
    y = np.array([label for _, label in views["full"]])
    for name, predictions in scores.items():
        results[name]["paired"] = comparison(y, scores["previous"]["full"], predictions["full"])
    tag = "flip" if args.flip_only else "refined"
    (ROOT / f"{tag}_report.json").write_text(json.dumps(results, indent=2))
    if not args.flip_only:
        template = pd.read_csv(DATA_DIR / "sample_submission.csv")
        if len(template) != 1000 or template.image_id.nunique() != 1000:
            raise ValueError("Invalid template")
        for key, filename in (("two_sizes", "two_sizes_candidate.csv"), ("high", "dino336_candidate.csv")):
            prob = scores[key]["test"]
            if not np.isfinite(prob).all():
                raise ValueError("Invalid test scores")
            frame = template.assign(label=(prob > .5).astype(int))
            path = ROOT / filename
            if args.reload:
                if not pd.read_csv(path).equals(frame):
                    raise ValueError("Reload mismatch")
                print("Verified", filename, frame.label.value_counts().to_dict())
            else:
                frame.to_csv(path, index=False)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
