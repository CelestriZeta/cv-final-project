"""Refit both methods without the smoothest training quartile and test the frozen choice."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from fusion import DEVICE, OUT, ROOT, SEEDS, cache, fit, paired_delta, predict, rows_by_view
from texture_model import augmented, columns, metrics
from train_augmented import read_view


def comparison(y, old, new):
    old_ok = (old > .5) == y
    new_ok = (new > .5) == y
    return dict(n=len(y), baseline=metrics(y, old > .5), fusion=metrics(y, new > .5),
                gained=int((new_ok & ~old_ok).sum()), lost=int((old_ok & ~new_ok).sum()),
                delta_ci=paired_delta(new_ok.astype(float) - old_ok))


def main():
    rows = rows_by_view()["train"]
    paths, labels = zip(*rows)
    y = np.array(labels)
    data = pd.read_csv(OUT / "distribution.csv").set_index("path").loc[list(paths)]
    if not np.array_equal(data.label, y):
        raise ValueError("Label mismatch")
    smooth = data.flat512.to_numpy() > data.flat512.quantile(.75)
    base = augmented(data)
    names = columns(base, "robust")
    blocks = [base[names]] + [read_view(OUT, kind, rows, names) for kind in ("aug", "mixed")]
    trees = clone(joblib.load(OUT / "augmented.joblib"))
    trees.fit(pd.concat([b.loc[~smooth] for b in blocks], ignore_index=True), np.tile(y[~smooth], 3))
    raw = cache("train", rows, "dino")
    altered = cache("mixed", rows, "dino")
    x = torch.from_numpy(np.concatenate([a[~smooth] for a in (raw, altered)])).to(DEVICE)
    target = torch.tensor(np.tile(y[~smooth], 2), device=DEVICE, dtype=torch.float32)
    models = [fit(x, target, seed) for seed in SEEDS]
    results = {}
    for view, features, pixels in [("clean", raw, blocks[0]), ("mixed", altered, blocks[2])]:
        z = torch.from_numpy(features[smooth]).to(DEVICE)
        p = trees.predict_proba(pixels.loc[smooth])[:, 1]
        q = np.stack([predict(model, z) for model in models])
        result = comparison(y[smooth], p, (p + q.mean(0))/2)
        result["seed_accuracy"] = [float((((p + s)/2 > .5) == y[smooth]).mean()) for s in q]
        print(view, result, flush=True)
        results[view] = result
    (ROOT / "confirmation.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
