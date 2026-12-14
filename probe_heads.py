"""Development-set ablations for the 336-pixel DINO feature blocks."""
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fusion import DEVICE, ROOT, SEEDS, average, cache, fit, predict, report, rows_by_view, texture
from refine import heads, infer, reduce_heads


def select(x, mode):
    shape = x.reshape(len(x), 4, 3, 384)
    blocks = {
        "cls": shape[:, :, :1],
        "patch": shape[:, :, 1:],
        "early": shape[:, :2],
        "late": shape[:, 2:],
        "std": shape[:, :, 2:],
        "all": shape,
    }
    return blocks[mode].reshape(len(x), -1)


def ridge(x, y, test):
    # Normalized linear least squares. Fit all statistics on the training fold.
    center = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    def standardize(z):
        return torch.nn.functional.normalize(((z-center)/scale).clamp(-6, 6), dim=1)
    a = standardize(x)
    gram = a.T @ a
    gram.diagonal().add_(.1)
    w = torch.linalg.solve(gram, a.T @ (2*y-1))
    return (5 * (standardize(test) @ w)).sigmoid().cpu().numpy()


def main():
    views = rows_by_view()
    views.pop("test")
    trees = texture(views)
    dino = reduce_heads(infer(heads(views, "336_", False), views, "336_"))
    scores = {"baseline": average([trees, dino]), "dino": dino}
    x = torch.from_numpy(np.concatenate([cache("336_"+k, views[k], "dino")
                                         for k in ("train", "mixed")])).to(DEVICE)
    y = torch.tensor([label for _, label in views["train"]]*2, device=DEVICE, dtype=torch.float32)
    targets = list(dino)
    test = torch.from_numpy(np.concatenate([cache("336_"+k, views[k], "dino") for k in targets])).to(DEVICE)
    sizes = np.cumsum([len(views[k]) for k in targets])[:-1]
    for mode in ("cls", "patch", "std", "early", "late", "all"):
        a, b = select(x, mode), select(test, mode)
        methods = {"ridge": ridge(a, y, b)}
        if mode != "all":
            methods["mlp"] = np.mean([predict(fit(a, y, seed), b) for seed in SEEDS], axis=0)
        for method, p in methods.items():
            branch = dict(zip(targets, np.split(p, sizes)))
            scores[mode+"_"+method] = average([trees, branch])
            scores[mode+"_"+method+"_blend"] = average([trees, dino, branch])
        print("processed", mode, flush=True)
    result = report(scores, views, reference_name="baseline")
    (ROOT / "ablation.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
