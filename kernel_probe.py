"""Block-normalized cosine and quadratic kernels on frozen DINO features."""
import argparse
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fusion import DEVICE, ROOT, cache, report, rows_by_view, texture, weighted_scales
from refine import heads, infer, reduce_heads
from ai_detection.data import DATA_DIR
from confirm_fusion import comparison
from view_probe import TRAINING


def fit_gate(raw, mixed):
    if raw.shape != mixed.shape:
        raise ValueError("Expected paired views")
    gate = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=300))
    with threadpool_limits(limits=4):
        return gate.fit(np.concatenate([raw, mixed]), np.repeat([0, 1], len(raw)))


def routed(gate, reference, combined, expanded, texture_score):
    # In the light variant reduce the texture share from 40% to 20% on altered images.
    return {
        "routed": reference + gate*(combined-reference),
        "light_routed": reference + gate*((4*combined-texture_score)/3-reference),
        "simple_routed": reference + gate*(expanded-reference),
    }


def normalized(train, target):
    mean = train.mean(0)
    scale = train.std(0).clamp_min(1e-5)

    def blocks(x):
        z = ((x-mean)/scale).clamp(-6, 6).reshape(len(x), 12, -1)
        return torch.nn.functional.normalize(z, dim=2).flatten(1) / np.sqrt(12.)

    return blocks(train), blocks(target)


def kernel_scores(train, target, y):
    """Return two regularized least-squares predictions using a dual solve."""
    train, target = normalized(train, target)
    y = y.to(train)
    gram = train @ train.T
    cross = target @ train.T
    result = {}
    for name in ("cosine", "quadratic"):
        if name == "quadratic":
            gram.addcmul_(gram, gram, value=.25)
            cross.addcmul_(cross, cross, value=.25)
        gram.diagonal().add_(.05)
        coef = torch.cholesky_solve((2*y-1)[:, None], torch.linalg.cholesky(gram))
        gram.diagonal().sub_(.05)
        result[name] = (5*(cross @ coef)).flatten().sigmoid().cpu().numpy()
    return result


def export_candidate(rows, prob, name, verify):
    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    if (len(rows) != 1000 or template.image_id.nunique() != 1000
            or template.image_id.tolist() != [Path(p).name for p, _ in rows]
            or prob.shape != (len(rows),) or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))):
        raise ValueError("Invalid template or scores")
    frame = template.assign(label=(prob > .5).astype(int))
    dest = ROOT / f"{name}_candidate.csv"
    if verify:
        pd.testing.assert_frame_equal(pd.read_csv(dest), frame)
    else:
        frame.to_csv(dest, index=False)
    print(dest.name, frame.label.value_counts().to_dict())


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    choices = ("combined_heads", "routed", "light_routed", "simple_routed")
    mode.add_argument("--export", choices=choices)
    mode.add_argument("--verify", choices=choices)
    mode.add_argument("--webp", action="store_true", help="Audit the locked routed model on WebP")
    args = parser.parse_args()
    views = rows_by_view()
    if not (args.export or args.verify):
        views.pop("test")
    if args.webp:
        views = {"train": views["train"], "mixed": views["mixed"], "webp": views["full"]}
    trees = texture(views)
    y = torch.tensor([v for _, v in views["train"]]*2, device=DEVICE, dtype=torch.float32)
    splits = np.cumsum([len(views[k]) for k in trees])[:-1]
    branches = []
    for prefix in ("336_", "504_"):
        def read(keys):
            a = np.concatenate([cache(prefix+k, views[k], "dino") for k in keys])
            return torch.from_numpy(a).to(DEVICE)
        result = kernel_scores(read(("train", "mixed")), read(trees), y)
        branch = {n: dict(zip(trees, np.split(s, splits))) for n, s in result.items()}
        branch["weighted"] = reduce_heads(infer(heads(views, prefix, False), views, prefix))
        extra = heads(views, prefix, False, training=TRAINING["expanded"], tag="expanded_")
        branch["expanded"] = reduce_heads(infer(extra, views, prefix))
        branches.append(branch)
    low, high = branches
    scores = {name: {k: weighted_scales(t, low[name][k], high[name][k]) for k, t in trees.items()}
              for name in low}
    for name in ("cosine", "quadratic"):
        scores[name+"_blend"] = {k: (scores[name][k]+scores["weighted"][k])/2 for k in trees}
    scores["combined_heads"] = {k: (scores["weighted"][k]+scores["quadratic"][k]+scores["expanded"][k])/3
                                for k in trees}
    gate = fit_gate(*(cache("336_"+k, views[k], "dino") for k in ("train", "mixed")))
    for k, t in trees.items():
        g = gate.predict_proba(cache("336_"+k, views[k], "dino"))[:, 1]
        variants = routed(g, scores["weighted"][k], scores["combined_heads"][k], scores["expanded"][k], t)
        for name, values in variants.items():
            scores.setdefault(name, {})[k] = values
    if args.webp:
        labels = np.array([label for _, label in views["webp"]])
        result = comparison(labels, scores["weighted"]["webp"], scores["routed"]["webp"])
        (ROOT / "webp.json").write_text(json.dumps(result, indent=2))
        print(result)
        return
    result = report(scores, views, reference_name="weighted")
    (ROOT / "kernels.json").write_text(json.dumps(result, indent=2))
    if "test" in views:
        name = args.export or args.verify
        export_candidate(views["test"], scores[name]["test"], name, args.verify)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
