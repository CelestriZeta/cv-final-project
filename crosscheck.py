"""Compare fixed 224 and equal-weight 224/336 fusion on four held-out texture strata."""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from confirm_fusion import comparison
from fusion import DEVICE, OUT, ROOT, SEEDS, cache, fit, paired_delta, predict, rows_by_view, weighted_scales
from texture_model import augmented, columns
from train_augmented import read_view


def strata(values):
    # Group all views of each ID together, never stratify on labels.
    order = np.argsort(values, kind="stable")
    return np.array_split(order, 4)


def visual_groups(features):
    # Use only per-image normalized frozen final CLS tokens for split construction.
    cls = features.reshape(len(features), 4, 3, 384)[:, -1, 0]
    vectors = cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-8)
    return KMeans(n_clusters=80, n_init=5, random_state=641).fit_predict(vectors)


def grouped_interval(diff, groups):
    # Sample whole visual clusters with replacement, weighting images equally.
    totals = np.bincount(groups, weights=diff)
    sizes = np.bincount(groups)
    draw = np.random.default_rng(2026).integers(0, len(sizes), (5000, len(sizes)))
    means = totals[draw].sum(1) / sizes[draw].sum(1)
    return [diff.mean(), *np.quantile(means, [.025, .975])]


def neural_scores(raw, mixed, y, keep, idx):
    x = torch.from_numpy(np.concatenate([a[keep] for a in (raw, mixed)])).to(DEVICE)
    target = torch.tensor(np.tile(y[keep], 2), device=DEVICE, dtype=torch.float32)
    models = [fit(x, target, seed) for seed in SEEDS]
    out = []
    for a in (raw, mixed):
        z = torch.from_numpy(a[idx]).to(DEVICE)
        out.append(np.mean([predict(m, z) for m in models], axis=0))
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true", help="Compare 336 against 504")
    parser.add_argument("--visual", action="store_true", help="Hold out whole visual clusters")
    args = parser.parse_args()
    rows = rows_by_view()["train"]
    paths, labels = zip(*rows)
    y = np.array(labels)
    data = pd.read_csv(OUT / "distribution.csv").set_index("path").loc[list(paths)]
    if not np.array_equal(data.label, y):
        raise ValueError("Label mismatch")
    base = augmented(data)
    names = columns(base, "robust")
    blocks = [base[names]] + [read_view(OUT, kind, rows, names) for kind in ("aug", "mixed")]
    prefixes = ("336_", "504_") if args.native else ("", "336_")
    features = [[cache(p+k, rows, "dino") for k in ("train", "mixed")] for p in prefixes]
    baseline = joblib.load(OUT / "augmented.joblib")
    old = np.full((2, len(rows)), np.nan)
    new = old.copy()
    high_only = old.copy()
    candidates = {"two_sizes": new, "high": high_only}
    if args.native:
        candidates["weighted"] = old.copy()
    folds = []
    splits = strata(data.flat512.to_numpy())
    if args.visual:
        with threadpool_limits(limits=4):
            groups = visual_groups(cache("train", rows, "dino"))
        splits = [idx for _, idx in GroupKFold(4).split(y, groups=groups)]
    for fold, idx in enumerate(splits):
        keep = np.ones(len(y), dtype=bool)
        keep[idx] = False
        trees = clone(baseline)
        trees.fit(pd.concat([b.loc[keep] for b in blocks], ignore_index=True), np.tile(y[keep], 3))
        t = np.array([trees.predict_proba(b.iloc[idx])[:, 1] for b in (blocks[0], blocks[2])])
        low, high = [neural_scores(*pair, y, keep, idx) for pair in features]
        old[:, idx] = (low+t)/2
        new[:, idx] = (low+high+t)/3
        high_only[:, idx] = (high+t)/2
        if args.native:
            candidates["weighted"][:, idx] = weighted_scales(t, low, high)
        folds.append({key: [comparison(y[idx], a[idx], b[idx]) for a, b in zip(old, candidate)]
                      for key, candidate in candidates.items()})
        print(fold, [(r["baseline"]["accuracy"], r["fusion"]["accuracy"]) for r in folds[-1]["high"]], flush=True)
    if not np.isfinite([old, *candidates.values()]).all():
        raise ValueError("Incomplete predictions")
    summary = {}
    for key, candidate in candidates.items():
        diffs = ((candidate > .5) == y).astype(float) - ((old > .5) == y)
        summary[key] = dict(clean=comparison(y, old[0], candidate[0]), mixed=comparison(y, old[1], candidate[1]),
                            joint_delta=paired_delta(diffs.mean(0)))
        if args.visual:
            summary[key]["cluster_intervals"] = [grouped_interval(d, groups)
                                                 for d in (*diffs, diffs.mean(0))]
    print(summary, flush=True)
    filename = "crosscheck504.json" if args.native else "crosscheck.json"
    if args.visual:
        filename = "visual_" + filename
    (ROOT / filename).write_text(json.dumps(dict(summary=summary, folds=folds), indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
