"""Train one 420px Compact head, paired against the deployed seed-42 baseline."""
import argparse
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from compact_fusion import BlockHead, features, paired, restore
from confirm_fusion import comparison
from deep_features import extra_op
from domain_probe import baseline, read, summarize
from fusion import DEVICE, ROOT, Head, fit, predict, report, rows_by_view


def train(x, y, mode, seed):
    if mode == "original" or mode in VIEWS:
        return fit(x, y, seed)
    torch.manual_seed(seed)
    cls = BlockHead if mode.startswith("norm") else Head
    net = cls(x.shape[1]).to(DEVICE)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(1e-5))
    if mode == "low_drop":
        net.layers[0].p = net.layers[4].p = .1
    if mode in ("drop", "norm_drop"):
        net.layers[0].p = .65
    if mode in ("strong", "drop_res"):
        net.scale[-648:].div_(2.)
    if mode == "weak_res":
        net.scale[-648:].mul_(2)
    epochs = 16 if mode == "long" else 10
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss = torch.nn.BCEWithLogitsLoss()
    target = y if mode == "hard" else .96*y+.02
    if mode == "smooth":
        target = .8*y+.1
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=DEVICE).split(256):
            z, t = x[idx], target[idx]
            if mode == "drop_res":
                z[:, -648:] *= (torch.rand((len(idx), 1), device=x.device) > .4)
            if mode in ("transfer", "norm_transfer"):
                n = len(x)//3
                a = torch.randint(n, idx.shape, device=x.device)
                z = z + .2*(x[a+n]-x[a])*torch.randn((len(idx), 1), device=x.device)
            if mode == "mix":
                a = torch.rand((len(idx), 1), device=DEVICE)*.4
                z = z.lerp(z.flip(0), a)
                t = t.lerp(t.flip(0), a[:, 0])
            if mode == "paired":
                # Interpolate between views of the same training image only.
                n = len(x)//3
                peer = (idx + n*torch.randint(1, 3, idx.shape, device=DEVICE)) % len(x)
                z = z.lerp(x[peer], torch.rand((len(idx), 1), device=DEVICE)*.5)
            opt.zero_grad(set_to_none=True)
            value = loss(net(z), t)
            value.backward()
            opt.step()
        scheduler.step()
    return net.eval()


def tensors(views, soft):
    labels, visual, residual = paired(views, "aug420")
    if soft:
        visual.append(features("soft", views["train"], "aug420"))
        residual.append(read("residual", "soft", views["train"]))
    x = torch.from_numpy(np.stack([np.concatenate([v, r], 1)
                                   for v, r in zip(visual, residual)])).to(DEVICE)
    y = torch.tensor(labels, dtype=torch.float32, device=DEVICE)
    return x, y


VIEWS = {"replace": [0, 1, 3], "soft": [0, 1, 2, 3], "repeat": [0, 1, 2, 3, 1],
         "merge": [0, 1, 3], "blend": [0, 1, 2], "swap": [0, 1, 2],
         "select": [0, 1, 2], "partial": [0, 1, 2], "double": [0, 1, 2]}


def extra_ops(n):
    # Same first draw as deep_features.extra_view, using the global training row ID.
    return torch.tensor([extra_op(i) for i in range(n)], device=DEVICE)


def train_views(x, y, mode, seed, ops=None):
    if mode == "merge":
        # Both runs use the same initialization, dropout sequence and batch order.
        head = train_views(x, y, "original", seed)
        other = train_views(x, y, "replace", seed).state_dict()
        with torch.no_grad():
            for k, value in head.state_dict().items():
                value.lerp_(other[k], .5)
        return head
    indices = VIEWS.get(mode, [0, 1, 2])
    rows = x[indices]
    if mode in ("select", "partial", "double"):
        mask = (ops == 0) | (ops == 3)
        if mode == "double":
            mask = ops == 3
        if mode == "partial":
            rows[2, mask] = torch.lerp(x[2, mask], x[3, mask], .5)
        else:
            rows[2, mask] = x[3, mask]
    if mode == "blend":
        rows[2].lerp_(x[3], .5)
    if mode == "swap":
        # Third view is balanced within the training fold, never a held-out image.
        rows[2, ::2] = x[3, ::2]
    return train(rows.flatten(0, 1), y.repeat(len(indices)), mode, seed)


def evaluate(views, x, y, args):
    rows = views["train"]
    ops = extra_ops(len(y))
    for tag in args.tags:
        fold, groups, _ = baseline(tag, rows)
        predictions = {}
        for mode in dict.fromkeys(["original", *args.modes]):
            seeds = list(dict.fromkeys([42, *args.seeds])) if mode == "original" else args.seeds
            for seed in seeds:
                name = mode if seed == 42 else f"{mode}_{seed}"
                p = np.full((2, len(rows)), np.nan)
                for i in range(4):
                    keep = torch.from_numpy(fold != i).to(DEVICE)
                    model = train_views(x[:, keep], y[keep], mode, seed, ops[keep])
                    test = x[:2, ~keep].flatten(0, 1)
                    p[:, fold == i] = predict(model, test).reshape(2, -1)
                predictions[name] = p
                print(tag, name, flush=True)
        results = summarize(predictions, y.cpu().numpy(), fold, groups, tag, "original")
        labels = y.cpu().numpy()
        for seed in args.seeds:
            if seed == 42:
                continue
            ref = predictions[f"original_{seed}"]
            for mode in args.modes:
                key = f"{mode}_{seed}"
                delta = ((predictions[key] > .5) == labels).astype(int) - ((ref > .5) == labels)
                results[key]["matched_seed_net"] = delta.sum(1).tolist()
                results[key]["matched_seed_last"] = delta[:, fold == 3].sum(1).tolist()
        for n, p in predictions.items():
            results[n]["last_fold"] = [comparison(y.cpu().numpy()[fold==3], a[fold==3], b[fold==3])
                                       for a, b in zip(predictions["original"], p)]
        dest = ROOT / f"tune_{args.run}_{tag}.json"
        dest.write_text(json.dumps(results, indent=2))


def fixed(views, x, y, args):
    views.pop("test")
    views["webp"] = views["full"]
    old = restore(torch.load(ROOT/"compact_aug420_joint_1.pt", map_location="cpu", weights_only=True))[0]
    models = {"original": old}
    for mode in args.modes:
        for seed in args.seeds:
            name = f"{mode}_{seed}"
            model = train_views(x, y, mode, seed, extra_ops(len(y)))
            models[name] = model
            bundle = dict(variant="aug420", mode=name, seeds=[seed], states=[model.state_dict()],
                          block_norm=isinstance(model, BlockHead))
            torch.save(bundle, ROOT / f"compact_aug420_{name}_1.pt")
    scores = {n: {} for n in models}
    for k, rows in views.items():
        if k in ("train", "mixed"):
            continue
        z = np.concatenate([features(k, rows, "aug420"), read("residual", k, rows)], 1)
        z = torch.from_numpy(z).to(DEVICE)
        for n, m in models.items():
            scores[n][k] = predict(m, z)
    webp = {n: s.pop("webp") for n, s in scores.items()}
    result = report(scores, views, reference_name="original")
    labels = np.array([v for _, v in views["full"]])
    for n in models:
        result[n]["webp"] = comparison(labels, webp["original"], webp[n])
        result[n]["clean"] = comparison(labels, scores["original"]["full"], scores[n]["full"])
        print(n, "webp", result[n]["webp"]["fusion"]["accuracy"])
    (ROOT / f"tune_{args.run}_fixed.json").write_text(json.dumps(result, indent=2))


def audit(views, args):
    rows = views["full"]
    labels = np.array([v for _, v in rows])
    z = np.concatenate([features("median", rows, "aug420"), read("residual", "median", rows)], 1)
    x = torch.from_numpy(z).to(DEVICE)
    def load(name):
        path = ROOT / f"compact_aug420_{name}_1.pt"
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        return predict(restore(bundle)[0], x)
    original = load("joint")
    result = {}
    for mode in args.modes:
        for seed in args.seeds:
            key = f"{mode}_{seed}"
            result[key] = comparison(labels, original, load(key))
            print(key, result[key])
    (ROOT / f"tune_{args.run}_median.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("modes", nargs="+", choices=["low_drop", "hard", "mix", "paired", "long", "weak_res",
                        "drop", "norm", "norm_drop", "strong", "drop_res", "smooth", "transfer", "norm_transfer",
                        *VIEWS])
    parser.add_argument("--tags", nargs="+", choices=["smooth", "texture", "visual"], default=["smooth"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fixed", action="store_true")
    group.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    if args.audit:
        audit(views, args)
        return
    x, y = tensors(views, bool(set(args.modes).intersection(VIEWS)))
    (fixed if args.fixed else evaluate)(views, x, y, args)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
