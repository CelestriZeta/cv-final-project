"""Compare fixed 224 and equal-weight 224/336 fusion on four held-out texture strata."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from confirm_fusion import comparison
from fusion import DEVICE, OUT, ROOT, SEEDS, cache, fit, paired_delta, predict, rows_by_view
from texture_model import augmented, columns
from train_augmented import read_view


def strata(values):
    # Group all views of each ID together, never stratify on labels.
    order = np.argsort(values, kind="stable")
    return np.array_split(order, 4)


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
    rows = rows_by_view()["train"]
    paths, labels = zip(*rows)
    y = np.array(labels)
    data = pd.read_csv(OUT / "distribution.csv").set_index("path").loc[list(paths)]
    if not np.array_equal(data.label, y):
        raise ValueError("Label mismatch")
    base = augmented(data)
    names = columns(base, "robust")
    blocks = [base[names]] + [read_view(OUT, kind, rows, names) for kind in ("aug", "mixed")]
    features = [[cache(p+k, rows, "dino") for k in ("train", "mixed")] for p in ("", "336_")]
    baseline = joblib.load(OUT / "augmented.joblib")
    old = np.full((2, len(rows)), np.nan)
    new = old.copy()
    high_only = old.copy()
    folds = []
    for fold, idx in enumerate(strata(data.flat512.to_numpy())):
        keep = np.ones(len(y), dtype=bool)
        keep[idx] = False
        trees = clone(baseline)
        trees.fit(pd.concat([b.loc[keep] for b in blocks], ignore_index=True), np.tile(y[keep], 3))
        t = np.array([trees.predict_proba(b.iloc[idx])[:, 1] for b in (blocks[0], blocks[2])])
        low, high = [neural_scores(*pair, y, keep, idx) for pair in features]
        old[:, idx] = (low+t)/2
        new[:, idx] = (low+high+t)/3
        high_only[:, idx] = (high+t)/2
        folds.append({key: [comparison(y[idx], a[idx], b[idx]) for a, b in zip(old, candidate)]
                      for key, candidate in (("two_sizes", new), ("high", high_only))})
        print(fold, [(r["baseline"]["accuracy"], r["fusion"]["accuracy"]) for r in folds[-1]["high"]], flush=True)
    if not np.isfinite([old, new, high_only]).all():
        raise ValueError("Incomplete predictions")
    summary = {}
    for key, candidate in (("two_sizes", new), ("high", high_only)):
        diffs = ((candidate > .5) == y).astype(float) - ((old > .5) == y)
        summary[key] = dict(clean=comparison(y, old[0], candidate[0]), mixed=comparison(y, old[1], candidate[1]),
                            joint_delta=paired_delta(diffs.mean(0)))
    print(summary, flush=True)
    (ROOT / "crosscheck.json").write_text(json.dumps(dict(summary=summary, folds=folds), indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
