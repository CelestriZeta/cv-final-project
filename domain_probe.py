"""Evaluate complementary branches against paired, held-out weighted predictions."""
import argparse
import json
import os

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from confirm_fusion import comparison
from crosscheck import grouped_interval, neural_scores
from fusion import DEVICE, ROOT, SEEDS, Head, cache, fit, paired_delta, predict, report, rows_by_view, texture, weighted_scales
from kernel_probe import export_candidate
from refine import heads, infer, reduce_heads


def read(branch, key, rows):
    if branch == "residual":
        return cache("residual_"+key, rows, "residual")
    return cache(branch+"_"+key, rows, "dino")


def hybrid(t, low, high, base, residual):
    return .15*t + .10*low + .20*high + .40*base + .15*residual


def joint_oof(views):
    rows = views["train"]
    y = np.array([v for _, v in rows])
    for tag in ("smooth", "visual", "texture"):
        fold, groups, parts = baseline(tag, rows)
        branches = []
        for name in ("base_336", "residual"):
            with np.load(ROOT / f"{name}_{tag}.npz") as f:
                if (f["paths"].tolist() != [p for p, _ in rows] or not np.array_equal(f["fold"], fold)
                        or f["scores"].shape != parts[0].shape):
                    raise ValueError(f"Misaligned {name} {tag} scores")
                branches.append(f["scores"])
        scores = {"weighted": weighted_scales(*parts), "hybrid": hybrid(*parts, *branches)}
        result = summarize(scores, y, fold, groups, tag)
        (ROOT / f"hybrid_{tag}.json").write_text(json.dumps(result, indent=2))


def variants(t, low, high, p, branch):
    reference = weighted_scales(t, low, high)
    out = dict(weighted=reference, single=p, add=.7*reference+.3*p)
    if branch == "residual":
        out["split_texture"] = weighted_scales((t+p)/2, low, high)
    else:
        out["split_deep"] = (reference+weighted_scales(t, p, p))/2
        out["replace_low"] = weighted_scales(t, p, high)
    return out


def baseline(tag, rows):
    with np.load(ROOT / f"baseline_{tag}.npz") as f:
        if list(zip(f["paths"].tolist(), f["labels"].tolist())) != rows:
            raise ValueError("Mismatched held-out predictions")
        fold, groups, parts = f["fold"], f["groups"], f["parts"]
        if (parts.shape != (3, 2, len(rows)) or not np.isfinite(parts).all()
                or set(fold) != set(range(4)) or fold.shape != (len(rows),)):
            raise ValueError("Invalid baseline folds")
        for i in range(4):
            if np.intersect1d(groups[fold == i], groups[fold != i]).size:
                raise ValueError("Group crosses fold boundary")
        return fold, groups, parts


def summarize(scores, y, fold, groups, tag, reference_name="weighted"):
    reference = scores[reference_name]
    results = {}
    for name, p in scores.items():
        if not np.isfinite(p).all():
            raise ValueError(name)
        diff = ((p > .5) == y).astype(float) - ((reference > .5) == y)
        intervals = [grouped_interval(d, groups) if tag != "smooth" else paired_delta(d)
                     for d in (*diff, diff.mean(0))]
        counts = [diff[:, fold == i].sum(1).astype(int).tolist() for i in range(4)]
        results[name] = dict(clean=comparison(y, reference[0], p[0]),
                             mixed=comparison(y, reference[1], p[1]),
                             net=counts, intervals=intervals)
        print(tag, name, (100*((p > .5) == y).mean(1)).round(3), counts,
              (100*np.asarray(intervals[-1])).round(3), flush=True)
    return results


def cross_validate(views, branch, tags):
    rows = views["train"]
    y = np.array([v for _, v in rows])
    pair = [read(branch, k, rows) for k in ("train", "mixed")]
    for tag in tags:
        fold, groups, parts = baseline(tag, rows)
        p = np.full_like(parts[0], np.nan)
        for i in range(4):
            idx = np.flatnonzero(fold == i)
            p[:, idx] = neural_scores(*pair, y, fold != i, idx)
            print(tag, i, flush=True)
        result = summarize(variants(*parts, p, branch), y, fold, groups, tag)
        (ROOT / f"{branch}_{tag}.json").write_text(json.dumps(result, indent=2))
        np.savez(ROOT / f"{branch}_{tag}.npz", fold=fold, paths=[r[0] for r in rows], scores=p)


def new_scores(views, branch, refit):
    if refit:
        x = np.concatenate([read(branch, k, views[k]) for k in ("train", "mixed")])
        x = torch.from_numpy(x).to(DEVICE)
        y = torch.tensor([v for _, v in views["train"]]*2, device=DEVICE, dtype=torch.float32)
        for seed in SEEDS:
            torch.save(fit(x, y, seed).state_dict(), ROOT / f"domain_{branch}_{seed}.pt")
    models = []
    for seed in SEEDS:
        state = torch.load(ROOT / f"domain_{branch}_{seed}.pt", map_location="cpu", weights_only=True)
        model = Head(len(state["mean"]))
        model.load_state_dict(state)
        models.append(model.to(DEVICE).eval())
    scores = {}
    for k, rows in views.items():
        if k not in ("train", "mixed"):
            x = torch.from_numpy(read(branch, k, rows)).to(DEVICE)
            scores[k] = np.mean([predict(m, x) for m in models], axis=0)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("branch", choices=("residual", "base_336", "hybrid"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oof", action="store_true")
    mode.add_argument("--texture", action="store_true")
    mode.add_argument("--export", action="store_true", help="Write hybrid_candidate.csv")
    mode.add_argument("--verify", action="store_true", help="Recompute and verify hybrid_candidate.csv")
    args = parser.parse_args()
    views = rows_by_view()
    if args.branch == "hybrid" and args.oof:
        joint_oof(views)
        return
    if args.branch == "hybrid" and args.texture:
        parser.error("Use hybrid --oof to compare all three splits")
    if args.oof or args.texture:
        cross_validate(views, args.branch, ("texture",) if args.texture else ("smooth", "visual"))
        return
    exporting = args.export or args.verify
    if exporting and args.branch != "hybrid":
        parser.error("Only the selected hybrid model supports export")
    if not exporting:
        views.pop("test")
    views["webp"] = views["full"]
    t = texture(views)
    low, high = [reduce_heads(infer(heads(views, prefix, False), views, prefix))
                 for prefix in ("336_", "504_")]
    if args.branch == "hybrid":
        base = new_scores(views, "base_336", False)
        residual = new_scores(views, "residual", False)
        scores = {"weighted": {k: weighted_scales(t[k], low[k], high[k]) for k in t},
                  "hybrid": {k: hybrid(t[k], low[k], high[k], base[k], residual[k]) for k in t}}
    else:
        new = new_scores(views, args.branch, True)
        scores = {}
        for k in t:
            for n, values in variants(t[k], low[k], high[k], new[k], args.branch).items():
                scores.setdefault(n, {})[k] = values
    webp = {n: s.pop("webp") for n, s in scores.items()}
    result = report(scores, views, reference_name="weighted")
    y = np.array([v for _, v in views["full"]])
    for n, s in scores.items():
        result[n]["webp"] = comparison(y, webp["weighted"], webp[n])
        result[n]["clean"] = comparison(y, scores["weighted"]["full"], s["full"])
        print(n, "WebP", result[n]["webp"]["fusion"]["accuracy"])
    if exporting:
        export_candidate(views["test"], scores["hybrid"]["test"], "hybrid", args.verify)
    else:
        (ROOT / f"{args.branch}_fixed.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
