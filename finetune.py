"""Fine-tune one pretrained DINOv2 block with spatially subsampled patch tokens."""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from compact_fusion import features, restore
from confirm_fusion import comparison
from deep_features import encoders, rows_by_view
from domain_probe import baseline, read, summarize
from fusion import DEVICE, ROOT, Head, fit, predict, report
from token_cache import load_tokens

TRAIN = ("train", "mixed", "extra")


class LowRank(nn.Module):
    """Train a rank-r change to a frozen PyTorch linear layer."""
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))*2

    @torch.no_grad()
    def merged(self):
        self.base.weight.addmm_(self.up.weight, self.down.weight, alpha=2)
        return self.base


def adapters(block, merge=False):
    if not merge:
        block.requires_grad_(False)
    for parent, name in ((block.attention, "q_proj"), (block.attention, "v_proj"),
                         (block.mlp, "fc1"), (block.mlp, "fc2")):
        old = getattr(parent, name)
        setattr(parent, name, old.merged() if merge else LowRank(old))


def subset(tokens, offset=None):
    # Draw one phase from each 2x2 group on the cached 10x10 grid per image.
    b, _, d = tokens.shape
    phase = torch.randint(4, (b, 1), device=tokens.device) if offset is None else offset
    start = torch.arange(25, device=tokens.device)[None, :]
    idx = 1 + start//5*20 + start%5*2 + phase//2*10 + phase%2
    patches = tokens.gather(1, idx.unsqueeze(-1).expand(b, -1, d))
    return torch.cat([tokens[:, :1], patches], 1)


def pooled(h):
    var, mean = torch.var_mean(h[:, 1:].float(), dim=1, correction=0)
    return torch.cat([h[:, 0].float(), mean, (var+1e-6).sqrt()], 1)


def substitute(x, block_stats, block):
    start = (block//3-1)*2304
    return torch.cat([x[:, :start], block_stats, x[:, start+2304:]], 1)


def block_features(block, tokens):
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda):
        return pooled(block(tokens.float()))


def phases(block, tokens):
    return torch.stack([block_features(block, subset(tokens, i)) for i in range(4)]).mean(0)


def tensor_data(views, keys, block):
    xs, labels = [], []
    total = sum(len(views["train"] if k in ("soft","extra") else views[k]) for k in keys)
    tokens = torch.empty((total, 101, 768), dtype=torch.float16, device=DEVICE)
    offset = 0
    for k in keys:
        rows = views["train"] if k in ("soft","extra") else views[k]
        xs.append(np.concatenate([features(k, rows, "aug420"), read("residual", k, rows)], 1))
        labels.extend(y for _, y in rows)
        data = load_tokens(block, k, rows)
        for i in range(0, len(rows), 512):
            a = torch.from_numpy(data[i:i+512].copy())
            tokens[offset:offset+len(a)].copy_(a)
            offset += len(a)
    return torch.from_numpy(np.concatenate(xs)).to(DEVICE), tokens, torch.tensor(labels, dtype=torch.float32, device=DEVICE)


def indices(mask, count):
    ids = np.flatnonzero(mask)
    return torch.tensor(np.concatenate([ids + i*len(mask) for i in range(count)]), device=DEVICE)


def train(data, ids, original, args):
    x, tokens, y = data
    torch.manual_seed(args.seed)
    block = copy.deepcopy(original).to(DEVICE).train()
    head = Head(x.shape[1]+(2304 if args.lora else 0)).to(DEVICE)
    if args.lora:
        adapters(block)
    def combine(a, b):
        return torch.cat([a,b], 1) if args.lora else substitute(a, b, args.block)
    with torch.no_grad():
        sample = ids[torch.randperm(len(ids), device=DEVICE)[:1536]]
        stats = torch.cat([block_features(block, subset(tokens[j], 0) if args.lora else tokens[j])
                           for j in sample.split(128)])
        inputs = x[ids]
        head.mean.copy_(combine(inputs.mean(0, keepdim=True), stats.mean(0, keepdim=True))[0])
        head.scale.copy_(combine(inputs.std(0, keepdim=True), stats.std(0, keepdim=True))[0].clamp_min(1e-5))
        del inputs
    if args.lr == 0:
        block.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": block.parameters(), "lr": args.lr},
                             {"params": head.parameters(), "lr": .001}], weight_decay=.05, fused=DEVICE=="cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(args.epochs):
        start = time.monotonic()
        total = torch.zeros((), device=DEVICE)
        for j in ids[torch.randperm(len(ids), device=DEVICE)].split(128):
            opt.zero_grad(set_to_none=True)
            h = subset(tokens[j]) if args.lora else tokens[j]
            f = block_features(block, h)
            pred = head(combine(x[j], f))
            loss = loss_fn(pred, .96*y[j]+.02)
            loss.backward()
            nn.utils.clip_grad_norm_(block.parameters(), 1.)
            opt.step()
            total += loss.detach()*len(j)
        scheduler.step()
        print(epoch+1, "loss", round(total.item()/len(ids), 5), "seconds", round(time.monotonic()-start, 1), flush=True)
        if not torch.isfinite(total):
            raise ValueError("Training diverged")
    if args.lora:
        adapters(block, merge=True)
    change = (block.attention.q_proj.weight.detach().cpu() - original.attention.q_proj.weight).norm().item()
    if args.lr and not change > 0:
        raise RuntimeError("Pretrained attention did not change")
    print("query weight delta norm", change, flush=True)
    return block.eval(), head.eval()


@torch.no_grad()
def infer(data, ids, models, number):
    x, tokens, _ = data
    block, head = models
    scores = []
    for j in ids.split(128):
        f = phases(block, tokens[j]) if head.mean.numel() > x.shape[1] else block_features(block, tokens[j])
        inputs = torch.cat([x[j],f], 1) if head.mean.numel() > x.shape[1] else substitute(x[j], f, number)
        scores.append(head(inputs).sigmoid())
    return torch.cat(scores).cpu().numpy()


def partition(tag, rows):
    if tag != "saturation":
        return baseline(tag, rows)[:2]
    import pandas as pd
    from crosscheck import strata
    frame = pd.read_csv(ROOT.parent/"distribution.csv", usecols=["path", "saturation"])
    values = frame.set_index("path").loc[[p for p, _ in rows], "saturation"].to_numpy()
    if len(values) != len(rows) or not np.isfinite(values).all():
        raise ValueError("Missing or duplicate saturation values")
    fold = np.empty(len(rows), dtype=int)
    for i, ids in enumerate(strata(values)):
        fold[ids] = i
    return fold, np.arange(len(rows))


def oof(views, data, original, args):
    rows = views["train"]
    x, _, target = data
    ref_x = x
    if args.soft:
        extra = np.concatenate([features("extra", rows, "aug420"), read("residual", "extra", rows)], 1)
        ref_x = torch.cat([x[:2*len(rows)], torch.from_numpy(extra).to(DEVICE)])
    y = target[:len(rows)].cpu().numpy()
    for tag in args.tags:
        fold, groups = partition(tag, rows)
        old = np.full((2, len(rows)), np.nan)
        new = old.copy()
        for i in range(4):
            if args.last and i != 3:
                continue
            tr, val = indices(fold != i, len(TRAIN)), indices(fold == i, 2)
            reference = fit(ref_x[tr], target[tr], args.seed)
            old[:, fold==i] = predict(reference, x[val]).reshape(2, -1)
            models = train(data, tr, original, args)
            new[:, fold==i] = infer(data, val, models, args.block).reshape(2, -1)
            print(tag, i, "net", (((new[:,fold==i]>.5)==y[fold==i]).sum(1) -
                                  ((old[:,fold==i]>.5)==y[fold==i]).sum(1)), flush=True)
            del models
        suffix = "_last" if args.last else ""
        np.savez(ROOT/f"{args.name}_{tag}{suffix}.npz", compact=old, tuned=new,
                 paths=[p for p, _ in rows], fold=fold)
        if args.last:
            result = [comparison(y[fold==3], a[fold==3], b[fold==3]) for a,b in zip(old,new)]
        else:
            result = summarize({"compact": old, "tuned": new}, y, fold, groups, tag, "compact")
        (ROOT/f"{args.name}_{tag}{suffix}.json").write_text(json.dumps(result, indent=2))


def fixed(views, data, original, args):
    models = train(data, torch.arange(len(data[0]), device=DEVICE), original, args)
    bundle = {"number": args.block, "block": models[0].state_dict(), "head": models[1].state_dict(),
              "variant": "aug420", "mode": args.name, "seeds": [args.seed]}
    torch.save(bundle, ROOT/f"{args.name}.pt")
    reference = restore(torch.load(ROOT/"compact_aug420_joint_1.pt", weights_only=True, map_location="cpu"))[0]
    scores = {"compact": {}, "tuned": {}}
    for key in ("full", "jpeg", "resize", "blur", "chain", "double", "webp", "median"):
        test = tensor_data(views, [key], args.block)
        scores["compact"][key] = predict(reference, test[0])
        scores["tuned"][key] = infer(test, torch.arange(len(test[0]), device=DEVICE), models, args.block)
        del test
    y = np.array([v for _, v in views["full"]])
    np.savez(ROOT/f"{args.name}_fixed.npz", **scores["tuned"])
    extra = {k: comparison(y, scores["compact"].pop(k), scores["tuned"].pop(k)) for k in ("webp","median")}
    result = report(scores, views, reference_name="compact")
    result.update(extra)
    (ROOT/f"{args.name}_fixed.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, choices=(6,12), default=12)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--tags", nargs="+", default=["smooth"], choices=("smooth","visual","texture","saturation"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--last", action="store_true")
    mode.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    args.name = f"ft_b{args.block}_e{args.epochs}_lr{args.lr:g}_s{args.seed}"
    if args.lora:
        args.name += "_lora4"
    if args.soft:
        args.name += "_soft"
    views = rows_by_view()
    views["webp"] = views["median"] = views["full"]
    original = encoders(True, True)["dino"].encoder.layer[args.block-1]
    data = tensor_data(views, ("train","mixed","soft") if args.soft else TRAIN, args.block)
    (fixed if args.fixed else oof)(views, data, original, args)


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
