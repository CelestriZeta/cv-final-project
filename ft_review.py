"""Evaluate a shared encoder with equal-weight Compact and adapted heads."""
import argparse
import json

import numpy as np
import torch

from compact_fusion import features, restore
from confirm_fusion import comparison
from deep_features import rows_by_view
from compact_fusion import cached_fold
from crosscheck import grouped_interval
from domain_probe import baseline, hybrid, read, summarize
from finetune import partition
from fusion import DEVICE, ROOT, paired_delta, predict, report


def name(seed, frozen=False):
    lr = "0" if frozen else "0.00015"
    return f"ft_b6_e6_lr{lr}_s{seed}_lora4_soft"


def fold_scores(rows, tag, seed, frozen=False):
    fold, groups = partition(tag, rows)
    with np.load(ROOT / f"{name(seed, frozen)}_{tag}.npz") as f:
        if (f["paths"].tolist() != [p for p, _ in rows] or not np.array_equal(f["fold"], fold)
                or f["compact"].shape != (2,len(rows)) or f["tuned"].shape != (2,len(rows))):
            raise ValueError("Incompatible fold predictions")
        return fold, groups, f["compact"], f["tuned"]


def compare_folds(views, seed, tag, control):
    rows = views["train"]
    labels = np.array([y for _,y in rows])
    fold, groups, old, tuned = fold_scores(rows, tag, seed)
    shared = (old+tuned)/2
    scores = {"compact": old, "tuned": tuned, "shared": shared}
    if control:
        _, _, paired_old, frozen = fold_scores(rows, tag, seed, True)
        np.testing.assert_allclose(old, paired_old, atol=1e-5)
        scores["control"] = (old+frozen)/2
    result = summarize(scores, labels, fold, groups, tag, "compact")
    def delta(reference):
        diff = ((shared > .5) == labels).astype(float) - ((reference > .5) == labels)
        avg = diff.mean(0)
        return dict(net=diff.sum(1).tolist(),
                    interval=paired_delta(avg) if tag == "smooth" else grouped_interval(avg, groups))
    if seed == 42:
        parts = baseline(tag, rows)[2]
        base, residual = [cached_fold(n, rows, tag, fold) for n in ("base_336", "residual")]
        result["vs_hybrid"] = delta(hybrid(*parts, base, residual))
    if control:
        result["vs_control"] = delta(scores["control"])
    return result


def compare_fixed(views, bundle):
    reference = restore(bundle)[0]
    old = {}
    new = {}
    with np.load(ROOT / f"{name(42)}_fixed.npz") as f:
        for k in f.files:
            rows = views["full"] if k in ("webp", "median") else views[k]
            z = np.concatenate([features(k, rows, "aug420"), read("residual", k, rows)], 1)
            old[k] = predict(reference, torch.from_numpy(z).to(DEVICE))
            new[k] = (old[k]+f[k])/2
    labels = np.array([y for _,y in views["full"]])
    details = {k: comparison(labels, old.pop(k), new.pop(k)) for k in ("webp","median")}
    result = report({"compact": old, "shared": new}, views, reference_name="compact")
    result.update(details)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    bundle = torch.load(ROOT/"compact_aug420_joint_1.pt", map_location="cpu", weights_only=True)
    results = {"fixed": compare_fixed(views, bundle)}
    for tag in ("smooth", "visual", "texture"):
        results[tag] = compare_folds(views, 42, tag, args.control)
    if args.replicate:
        for seed in (17, 91):
            results[f"smooth_{seed}"] = compare_folds(views, seed, "smooth", False)
    (ROOT/"ft_shared_review.json").write_text(json.dumps(results, indent=2))
    if args.pack:
        tuned = torch.load(ROOT/f"{name(42)}.pt", map_location="cpu", weights_only=True)
        tuned["reference"] = bundle["states"][0]
        tuned["mode"] = "shared_lora"
        torch.save(tuned, ROOT/"ft_shared.pt")


if __name__ == "__main__":
    main()
