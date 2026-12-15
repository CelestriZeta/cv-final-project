"""Compare shared and specialized heads with the original weighted ensemble."""
import argparse
import json
import os

from threadpoolctl import threadpool_limits

from fusion import ROOT, average, report, rows_by_view, texture, weighted_scales
from refine import heads, infer, reduce_heads

TRAINING = {
    "weighted": ("train", "mixed"),
    "clean": ("train",),
    "distorted": ("mixed",),
    "expanded": ("train", "mixed", "extra"),
}


def evaluate(views, name, reload):
    scores = []
    for prefix in ("336_", "504_"):
        models = heads(views, prefix, not reload and name != "weighted",
                       training=TRAINING[name], tag="" if name == "weighted" else name+"_")
        scores.append(reduce_heads(infer(models, views, prefix)))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    args = parser.parse_args()
    views = rows_by_view()
    views.pop("test")
    trees = texture(views)
    scores = {}
    for name in TRAINING:
        if args.skip_extra and name == "expanded":
            continue
        low, high = evaluate(views, name, args.reload)
        scores[name] = {k: weighted_scales(trees[k], low[k], high[k]) for k in trees}
    scores["specialists"] = average([scores["clean"], scores["distorted"]])
    if "expanded" in scores:
        scores["combined"] = average([scores["weighted"], scores["expanded"]])
    result = report(scores, views, reference_name="weighted")
    tag = "partial" if args.skip_extra else "full"
    (ROOT / f"views_{tag}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
