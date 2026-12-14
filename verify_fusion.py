"""Reload the three DINO heads and verify the selected fusion on validation and test."""
import json
import os

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ai_detection.data import DATA_DIR
from confirm_fusion import comparison
from fusion import DEVICE, ROOT, SEEDS, Head, cache, predict, rows_by_view, texture


def main():
    views = rows_by_view()
    probs = texture({key: views[key] for key in ("full", "test")})
    for key in probs:
        x = torch.from_numpy(cache(key, views[key], "dino")).to(DEVICE)
        predictions = []
        for seed in SEEDS:
            head = Head(x.shape[1])
            head.load_state_dict(torch.load(ROOT / f"dino_{seed}.pt", map_location="cpu", weights_only=True))
            predictions.append(predict(head.eval().to(DEVICE), x))
        final = (np.mean(predictions, axis=0) + probs[key]) / 2
        if not np.isfinite(final).all():
            raise ValueError("Non-finite prediction")
        if key == "full":
            y = np.array([label for _, label in views[key]])
            report = comparison(y, probs[key], final)
            print(report)
            (ROOT / "verified.json").write_text(json.dumps(report, indent=2))
        else:
            sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
            actual = pd.read_csv(ROOT / "dino_texture_candidate.csv")
            expected = sample.assign(label=(final > .5).astype(int))
            if not actual.equals(expected) or actual.image_id.nunique() != 1000 or len(actual) != 1000:
                raise ValueError("CSV mismatch")
            print("Verified", actual.label.value_counts().to_dict())


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
