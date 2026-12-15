"""Compare cross-scale heads against the frozen 336/504 ensemble."""
import argparse
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fusion import DEVICE, ROOT, SEEDS, cache, fit, predict, report, rows_by_view, texture, weighted_scales
from refine import heads, infer, reduce_heads


def features(low, high, mode):
    if low.shape != high.shape:
        raise ValueError("Scale mismatch")
    delta = high - low
    if mode == "delta":
        return delta
    if mode == "joint":
        return np.concatenate([high, delta], axis=1)
    raise ValueError(mode)


def trained_branch(views, mode, reload):
    prefix = mode + "_"
    def read(key):
        rows = views[key]
        return features(cache("336_"+key, rows, "dino"), cache("504_"+key, rows, "dino"), mode)

    if not reload:
        x = torch.from_numpy(np.concatenate([read(k) for k in ("train", "mixed")])).to(DEVICE)
        y = torch.tensor([v for _, v in views["train"]]*2, device=DEVICE, dtype=torch.float32)
        for seed in SEEDS:
            torch.save(fit(x, y, seed).state_dict(), ROOT / f"dino_{prefix}{seed}.pt")
    models = heads(views, prefix, False)
    scores = {}
    for key in views:
        if key not in ("train", "mixed"):
            z = torch.from_numpy(read(key)).to(DEVICE)
            scores[key] = np.mean([predict(m, z) for m in models], axis=0)
    return scores


def variants(t, low, high, delta, joint, crop=None):
    old = weighted_scales(t, low, high)
    deep = (low + 2*high)/3
    scores = dict(weighted=old, deep=deep, light=.2*t+.8*deep,
                  delta=.4*t+.6*delta, joint=.4*t+.6*joint,
                  blend=.2*t+.2*low+.3*high+.3*joint)
    if crop is not None:
        scores.update(crop=weighted_scales(t, low, crop),
                      four=.2*t+.2*low+.3*high+.3*crop,
                      all_views=.2*(t+low+high+crop+joint))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--skip-crop", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    views.pop("test")
    trees = texture(views)
    def branch(prefix, train=False):
        return reduce_heads(infer(heads(views, prefix, train), views, prefix))
    parts = [trees, branch("336_"), branch("504_")]
    parts.extend(trained_branch(views, m, args.reload) for m in ("delta", "joint"))
    if not args.skip_crop:
        parts.append(branch("crop_504_", not args.reload))
    scores = {}
    for key in trees:
        for name, values in variants(*(p[key] for p in parts)).items():
            scores.setdefault(name, {})[key] = values
    results = report(scores, views, reference_name="weighted")
    tag = "partial" if args.skip_crop else "full"
    (ROOT / f"scales_{tag}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
