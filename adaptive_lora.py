"""Select raw residual or early DINO evidence without a second backbone pass."""
import argparse
import json

import numpy as np
import torch
from torch import nn

import codec_router
from codec_head import VIEWS, combine, inputs, train_head
from confirm_fusion import comparison
from deep_features import rows_by_view
from domain_probe import read, summarize
from ft_review import fold_scores, name
from fusion import DEVICE, ROOT, Head, fit, predict, report


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.clean = Head(648)
        self.raw = Head(648)
        self.early = Head(4608)

    def forward(self, x, base, codec):
        residual = x[:, -648:]
        gate = self.clean(residual).sigmoid()
        raw = self.raw(residual).sigmoid()
        early = self.early(x[:, :4608]).sigmoid()
        specialist = torch.lerp(early, raw, gate)
        p, expert = codec(x).sigmoid().unbind(1)
        weight = (p-.5).clamp_min(0)*1.5
        # Preserve the original WebP route where its detector is confident.
        adjusted = torch.lerp(base, specialist, .4*(1-p))
        return torch.lerp(adjusted, expert, weight)


def train(x, y, mask, seed, detail=None):
    model = Experts()
    res = x[:, :, -648:]
    model.raw = train_head(res, y, mask, 1, seed)
    early = x[:3, :, :4608]
    if detail is not None:
        early = torch.cat([early, detail.unsqueeze(0)])
    model.early = train_head(early, y, mask, len(early), seed)
    a = res[:, mask].flatten(0, 1)
    target = torch.zeros(len(a), device=a.device)
    target[:int(mask.sum())] = 1
    model.clean = fit(a, target, seed)
    return model.eval()


@torch.no_grad()
def evaluate(model, codec, z, base):
    prob = torch.as_tensor(base, device=z.device)
    old = codec.route(z, prob)
    new = model(z, prob, codec)
    if not torch.isfinite(new).all():
        raise ValueError("Invalid prediction")
    return old.cpu().numpy(), new.cpu().numpy()


def fixed(views, x, y, seed, detail):
    bundle = torch.load(ROOT/"codec_router.pt", map_location="cpu", weights_only=True)
    codec = codec_router.Router(x.shape[-1]).to(DEVICE)
    codec.load_state_dict(bundle["router"])
    codec.eval()
    ref = Head(x.shape[-1]).to(DEVICE)
    ref.load_state_dict(bundle["reference"])
    ref.eval()
    model = train(x, y, np.ones(len(y), bool), seed, detail)
    scores = {k: {} for k in ("lora", "codec", "adaptive")}
    extra = {}
    with np.load(ROOT/f"{name(42)}_fixed.npz") as tuned:
        for key in tuned.files:
            rows = views["full"] if key in ("webp", "median") else views[key]
            z = inputs(key, rows)
            base = combine(predict(ref, z), tuned[key])
            old, new = evaluate(model, codec, z, base)
            if key in ("webp", "median"):
                labels = np.array([v for _, v in rows])
                extra[key] = {k: comparison(labels, p, new) for k, p in (("lora",base), ("codec",old))}
                print(key, [int(((s>.5)==labels).sum()) for s in (base,old,new)], flush=True)
            else:
                for k, s in zip(scores, (base,old,new)):
                    scores[k][key] = s
    result = report(scores, views, reference_name="lora")
    result.update(extra)
    mode = "adaptive" if detail is None else "adaptive_detail"
    if seed == 42:
        bundle["mode"] = mode
        bundle["experts"] = model.cpu().state_dict()
        torch.save(bundle, ROOT/f"{mode}.pt")
    (ROOT/f"{mode}_fixed_{seed}.json").write_text(json.dumps(result, indent=2))


def folds(rows, x, y, seed, tags, detail):
    for tag in tags:
        fold, groups, old, tuned = fold_scores(rows, tag, seed)
        base = combine(old, tuned)
        prior = np.full_like(base, np.nan)
        out = np.full_like(base, np.nan)
        for i in range(4):
            mask = fold != i
            model = train(x, y, mask, seed, detail)
            codec = codec_router.train(x, y, mask, seed)
            val = x[:2, ~mask].flatten(0, 1)
            a, b = evaluate(model, codec, val, base[:, ~mask].flatten())
            prior[:, ~mask] = a.reshape(2, -1)
            out[:, ~mask] = b.reshape(2, -1)
        scores = {"lora": base, "codec": prior, "adaptive": out}
        labels = y.cpu().numpy()
        result = summarize(scores, labels, fold, groups, tag, "lora")
        result["vs_codec"] = summarize({"codec": prior, "adaptive": out}, labels, fold, groups,
                                       tag, "codec")["adaptive"]
        mode = "adaptive" if detail is None else "adaptive_detail"
        (ROOT/f"{mode}_{seed}_{tag}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--seed", type=int, choices=(42, 17, 91), default=42)
    parser.add_argument("--tags", nargs="+", choices=("smooth","visual","texture","saturation"))
    args = parser.parse_args()
    views = rows_by_view()
    rows = views["train"]
    detail = None
    if args.detail:
        detail = torch.from_numpy(read("base_420", "detail", rows)[:, :4608]).to(DEVICE)
    x = torch.stack([inputs(k, rows) for k in VIEWS])
    y = torch.tensor([v for _, v in rows], dtype=torch.float32, device=DEVICE)
    if args.fixed:
        fixed(views, x, y, args.seed, detail)
    else:
        tags = args.tags or (["smooth","visual","texture"] if args.seed == 42 else ["smooth"])
        folds(rows, x, y, args.seed, tags, detail)


if __name__ == "__main__":
    main()
