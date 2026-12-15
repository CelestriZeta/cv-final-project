"""One frozen Base encoder. Fit or reload compact heads without Hybrid checkpoints."""
import argparse
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from confirm_fusion import comparison
from domain_probe import baseline, hybrid, new_scores, read, summarize
from fusion import DEVICE, ROOT, SEEDS, Head, fit, predict, report, rows_by_view, texture
from refine import heads, infer, reduce_heads


class BlockHead(Head):
    """Normalize per-image DINO responses independently of residual energy."""
    def forward(self, x):
        z = ((x-self.mean)/self.scale).clamp(-6, 6)
        visual = z[:, :-648].reshape(len(z), 12, 768)
        visual = torch.nn.functional.normalize(visual, dim=2).flatten(1)*768**.5
        residual = torch.nn.functional.normalize(z[:, -648:], dim=1)*648**.5
        return self.layers(torch.cat([visual, residual], 1)).flatten()


class AdaptiveHead(Head):
    """Use the visual features to attenuate residuals after image processing."""
    def __init__(self, width):
        super().__init__(width)
        self.gate = torch.nn.Linear(width-648, 1)

    def outputs(self, x):
        z = ((x-self.mean)/self.scale).clamp(-6, 6)
        visual, residual = z[:, :-648], z[:, -648:]
        clean = self.gate(visual)
        combined = torch.cat([visual, 3*clean.sigmoid()*residual], dim=1)
        return self.layers(combined).flatten(), clean.flatten()

    def forward(self, x):
        return self.outputs(x)[0]


def adaptive_fit(x, y, seed):
    if len(y) % 2 or not torch.equal(*y.chunk(2)):
        raise ValueError("Expected clean rows followed by aligned mixed rows")
    torch.manual_seed(seed)
    model = AdaptiveHead(x.shape[1]).to(x.device)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(1e-5))
    clean = (torch.arange(len(y), device=x.device) < len(y)//2).float()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    loss = torch.nn.BCEWithLogitsLoss()
    for _ in range(10):
        for index in torch.randperm(len(x), device=x.device).split(256):
            opt.zero_grad(set_to_none=True)
            pred, gate = model.outputs(x[index])
            value = loss(pred, .96*y[index]+.02) + .1*loss(gate, clean[index])
            value.backward()
            opt.step()
        scheduler.step()
    return model.eval()


def features(key, rows, variant):
    if variant in ("336", "aug"):
        return read("base_336", key, rows)
    if variant in ("plain", "aug420") and (ROOT / f"dino_base_420_{key}.npz").exists():
        return read("base_420", key, rows)
    x = read("base_spatial_420", key, rows)
    if variant in ("plain", "aug420"):
        return x.reshape(len(x), 4, 4, 768)[:, :, :3].reshape(len(x), -1)
    return x


def paired(views, variant):
    labels = np.array([v for _, v in views["train"]])
    if views["mixed"] != views["train"]:
        raise ValueError("Expected aligned training rows")
    keys = ("train", "mixed", "extra") if variant in ("aug", "aug420") else ("train", "mixed")
    visual = [features(k, views["train"], variant) for k in keys]
    residual = [read("residual", k, views["train"]) for k in keys]
    return labels, visual, residual


def learn(visual, residual, y, mode, seeds):
    x = visual if mode == "late" else np.concatenate([visual, residual], axis=1)
    x = torch.from_numpy(x).to(DEVICE)
    target = torch.tensor(y, device=DEVICE, dtype=torch.float32)
    if mode == "adaptive":
        return [adaptive_fit(x, target, s) for s in seeds]
    if mode == "diverse":
        # Vary training views only, preserving one shared feature vector at inference.
        n = len(y)//3
        if len(seeds) != 3 or len(y) != n*3 or not np.array_equal(y, np.tile(y[:n], 3)):
            raise ValueError("Expected three aligned views and three seeds")
        return [fit(x[:2*n], target[:2*n], seeds[0]),
                fit(x, target, seeds[1]),
                fit(torch.cat([x, x[n:2*n]]), torch.cat([target, target[n:2*n]]), seeds[2])]
    width = 0 if mode == "late" else residual.shape[1]
    gain = {"boost": 3., "balanced": 1.6}.get(mode, 1.)
    return [fit(x, target, s, tail_width=width, tail_gain=gain) for s in seeds]


def score(models, visual, residual, mode):
    x = visual if mode == "late" else np.concatenate([visual, residual], axis=1)
    z = torch.from_numpy(x).to(DEVICE)
    return np.stack([predict(m, z) for m in models])


def cached_fold(name, rows, tag, fold):
    with np.load(ROOT / f"{name}_{tag}.npz") as f:
        if (f["paths"].tolist() != [p for p, _ in rows] or not np.array_equal(f["fold"], fold)
                or f["scores"].shape != (2, len(rows)) or not np.isfinite(f["scores"]).all()):
            raise ValueError("Unaligned fold cache")
        return f["scores"]


def check(views, variant, modes, tags, seeds):
    y, visual, residual = paired(views, variant)
    rows = views["train"]
    for tag in tags:
        fold, groups, parts = baseline(tag, rows)
        base, r = [cached_fold(n, rows, tag, fold) for n in ("base_336", "residual")]
        scores = {"hybrid": hybrid(*parts, base, r)}
        if variant == "336":
            scores["base"] = base
            scores["pair"] = .7*base+.3*r
        for mode in modes:
            out = np.full((len(seeds), 2, len(rows)), np.nan)
            for i in range(4):
                train = fold != i
                test = np.flatnonzero(~train)
                def select(blocks, index):
                    return np.concatenate([a[index] for a in blocks])
                models = learn(select(visual, train), select(residual, train), np.tile(y[train], len(visual)), mode, seeds)
                prob = score(models, select(visual[:2], test), select(residual[:2], test), mode)
                out[:, :, test] = prob.reshape(len(seeds), 2, len(test))
            if mode == "late":
                scores["base"] = out.mean(0)
                out = .7*out+.3*r
            scores[mode] = out.mean(0)
            if len(seeds) > 1:
                scores[mode+"_first"] = out[0]
        result = summarize(scores, y, fold, groups, tag, reference_name="hybrid")
        path = ROOT / f"compact_{variant}_{'_'.join(modes)}_{len(seeds)}_{tag}.json"
        path.write_text(json.dumps(result, indent=2))


def train_head(views, variant, mode, seeds):
    y, visual, residual = paired(views, variant)
    models = learn(np.concatenate(visual), np.concatenate(residual), np.tile(y, len(visual)), mode, seeds)
    return {"variant": variant, "mode": mode, "seeds": list(seeds),
            "states": [m.cpu().state_dict() for m in models]}


def restore(bundle):
    cls = AdaptiveHead if bundle["mode"] == "adaptive" else Head
    if bundle.get("block_norm"):
        cls = BlockHead
    models = []
    for state in bundle["states"]:
        model = cls(len(state["mean"]))
        model.load_state_dict(state)
        models.append(model.to(DEVICE).eval())
    return models


def fixed(views, variant, mode, seeds, train_only=False):
    views.pop("test")
    views["webp"] = views["full"]
    tag = f"compact_{variant}_{mode}_{len(seeds)}"
    bundle = train_head(views, variant, mode, seeds)
    torch.save(bundle, ROOT / f"{tag}.pt")
    print("Saved", tag, flush=True)
    if train_only:
        return
    models = restore(bundle)
    t = texture(views)
    low, high = [reduce_heads(infer(heads(views, p, False), views, p)) for p in ("336_", "504_")]
    base, r = [new_scores(views, n, False) for n in ("base_336", "residual")]
    old, new = {}, {}
    for k in t:
        old[k] = hybrid(t[k], low[k], high[k], base[k], r[k])
        visual = features(k, views[k], variant)
        residual = read("residual", k, views[k])
        new[k] = score(models, visual, residual, mode).mean(0)
        if mode == "late":
            new[k] = .7*new[k]+.3*r[k]
    labels = np.array([v for _, v in views["full"]])
    webp = comparison(labels, old.pop("webp"), new.pop("webp"))
    result = report({"hybrid": old, tag: new}, views, reference_name="hybrid")
    result[tag].update(webp=webp, clean=comparison(labels, old["full"], new["full"]))
    print("WebP", webp["fusion"]["accuracy"], "joint delta", result[tag]["delta_ci"])
    (ROOT / f"{tag}_fixed.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("336", "plain", "spatial", "aug", "aug420"))
    parser.add_argument("--modes", nargs="+", choices=("late", "joint", "boost", "balanced", "adaptive", "diverse"), default=["joint"])
    parser.add_argument("--tags", nargs="+", choices=("smooth", "visual", "texture"), default=["smooth"])
    parser.add_argument("--single", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--fixed", action="store_true", help="Train heads and compare with Hybrid")
    action.add_argument("--train-only", action="store_true", help="Train standalone heads without Hybrid")
    args = parser.parse_args()
    if args.variant in ("aug", "aug420") and "adaptive" in args.modes:
        parser.error("Adaptive training requires paired views")
    if "diverse" in args.modes and (args.variant not in ("aug", "aug420") or args.single):
        parser.error("Diverse heads require aug or aug420 and three seeds")
    views = rows_by_view()
    seeds = SEEDS[:1] if args.single else SEEDS
    if args.fixed or args.train_only:
        for mode in args.modes:
            fixed(views.copy(), args.variant, mode, seeds, args.train_only)
    else:
        check(views, args.variant, args.modes, args.tags, seeds)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
