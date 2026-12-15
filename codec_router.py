"""Small compression detector and specialist for shared Compact LoRA features."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from codec_head import VIEWS, combine, inputs
from confirm_fusion import comparison
from deep_features import rows_by_view
from domain_probe import summarize
from ft_review import fold_scores, name
from fusion import DEVICE, ROOT, Head, predict, report


class Router(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Dropout(.35), nn.Linear(width, 64), nn.LayerNorm(64),
                                 nn.GELU(), nn.Dropout(.25), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(((x-self.mean)/self.scale).clamp(-6, 6))

    def route(self, x, base):
        gate, expert = self(x).sigmoid().unbind(1)
        # Only shift confident WebP-like examples toward the specialist.
        weight = (gate-.5).clamp_min(0)*1.5
        return torch.lerp(base, expert, weight)


def train(x, y, mask, seed):
    torch.manual_seed(seed)
    model = Router(x.shape[-1]).to(DEVICE)
    idx = torch.as_tensor(np.flatnonzero(mask), device=DEVICE)
    data = x.index_select(1, idx).flatten(0, 1)
    gate = (torch.arange(len(data), device=DEVICE)//len(idx) == VIEWS.index("codec")).float()
    labels = y[idx].repeat(len(x))
    model.mean.copy_(data.mean(0))
    model.scale.copy_(data.std(0).clamp_min(1e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(10):
        for j in torch.randperm(len(data), device=DEVICE).split(256):
            det, pred = model(data[j]).unbind(1)
            loss = bce(det, gate[j]) + (1 + 4*gate[j])*bce(pred, labels[j]*.96+.02)
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            opt.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def route(model, x, base):
    score = model.route(x, torch.as_tensor(base, device=DEVICE))
    if not score.isfinite().all():
        raise ValueError("Non-finite routed probabilities")
    return score.cpu().numpy()


def fixed(views, x, y, seed):
    bundle = torch.load(ROOT/"ft_shared.pt", map_location="cpu", weights_only=True)
    ref = Head(x.shape[-1]).to(DEVICE)
    ref.load_state_dict(bundle["reference"])
    ref.eval()
    model = train(x, y, np.ones(len(y), bool), seed)
    scores = {"lora": {}, "router": {}}
    extra = {}
    with np.load(ROOT/f"{name(42)}_fixed.npz") as tuned:
        for key in tuned.files:
            rows = views["full"] if key in ("webp", "median") else views[key]
            z = inputs(key, rows)
            old = combine(predict(ref, z), tuned[key])
            new = route(model, z, old)
            if key in ("webp", "median"):
                extra[key] = comparison(np.array([v for _, v in rows]), old, new)
                print(key, extra[key], flush=True)
            else:
                scores["lora"][key], scores["router"][key] = old, new
    result = report(scores, views, reference_name="lora")
    result.update(extra)
    if seed == 42:
        bundle["mode"] = "codec_router"
        bundle["router"] = model.cpu().state_dict()
        torch.save(bundle, ROOT/"codec_router.pt")
    suffix = "" if seed == 42 else f"_{seed}"
    (ROOT/f"codec_router_fixed{suffix}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 17, 91), default=42)
    args = parser.parse_args()
    views = rows_by_view()
    rows = views["train"]
    y = torch.tensor([v for _, v in rows], dtype=torch.float32, device=DEVICE)
    x = torch.stack([inputs(k, rows) for k in VIEWS])
    if args.fixed:
        return fixed(views, x, y, args.seed)
    for tag in (("smooth", "visual", "texture") if args.seed == 42 else ("smooth",)):
        fold, groups, old, tuned = fold_scores(rows, tag, args.seed)
        base = combine(old, tuned)
        out = np.full_like(base, np.nan)
        for i in range(4):
            model = train(x, y, fold != i, args.seed)
            val = x[:2, fold == i].flatten(0, 1)
            out[:, fold == i] = route(model, val, base[:, fold == i].flatten()).reshape(2, -1)
        result = summarize({"lora": base, "router": out}, y.cpu().numpy(), fold, groups, tag, "lora")
        (ROOT/f"codec_router_{args.seed}_{tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
