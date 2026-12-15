"""Predict from the competition ZIP with one encoder, no feature caches or legacy models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ai_detection.data import DATA_DIR
from compact_fusion import restore
from deep_features import decode, encoders, pool_states, tokens
from fusion import DEVICE, Head
from kernel_probe import export_candidate
from residual_features import describe


@torch.inference_mode()
def predict_zip(bundle, rows, batch, *, audit=None):
    if bundle["mode"] == "late":
        raise ValueError("Late fusion is a diagnostic and needs separate heads")
    net = encoders(True, base=True)["dino"].to(DEVICE).eval()
    reference = None
    router = None
    experts = None
    if "experts" in bundle:
        from adaptive_lora import Experts
        experts = Experts()
        experts.load_state_dict(bundle["experts"])
        experts.to(DEVICE).eval()
    if "router" in bundle:
        from codec_router import Router
        router = Router(len(bundle["router"]["mean"]))
        router.load_state_dict(bundle["router"])
        router.to(DEVICE).eval()
    if "reference" in bundle:
        reference = Head(len(bundle["reference"]["mean"]))
        reference.load_state_dict(bundle["reference"])
        reference.to(DEVICE).eval()
    if "block" in bundle:
        import copy
        from finetune import block_features, phases, substitute
        from token_cache import sample
        number = bundle["number"]
        tuned = copy.deepcopy(net.encoder.layer[number-1])
        tuned.load_state_dict(bundle["block"])
        model = Head(len(bundle["head"]["mean"]))
        model.load_state_dict(bundle["head"])
        models = [model.to(DEVICE).eval()]
    else:
        models = restore(bundle)
    mean = torch.tensor([.485, .456, .406], device=DEVICE)
    std = torch.tensor([.229, .224, .225], device=DEVICE)
    size = 336 if bundle["variant"] in ("336", "aug") else 420
    def prepare(item):
        i, raw = item
        rgb = decode((raw, "test", 0, 512))
        if audit is not None:
            rgb = audit(rgb, i)
        small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        return rgb, small
    scores = []
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    begin = perf_counter()
    archive_name = "test.zip" if audit is None else "train.zip"
    with ZipFile(DATA_DIR / archive_name) as archive, ThreadPoolExecutor(6) as workers:
        for start in range(0, len(rows), batch):
            inputs = [archive.read(p) for p, _ in rows[start:start+batch]]
            full, resized = zip(*workers.map(prepare, enumerate(inputs, start)))
            x = torch.from_numpy(np.stack(full)).to(DEVICE).permute(0, 3, 1, 2).contiguous().float()
            residual = torch.cat([describe(x), describe(F.avg_pool2d(x, 2))], 1)
            z = torch.from_numpy(np.stack(resized)).to(DEVICE)
            z = ((z/255.-mean)/std).permute(0, 3, 1, 2)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                if "block" in bundle:
                    hidden = net(pixel_values=z, output_hidden_states=True).hidden_states
                    h = sample(hidden[number-1]).half()
                    visual = pool_states(hidden)
                    del hidden
                else:
                    visual = tokens(net, z, spatial=bundle["variant"] == "spatial")
            if "block" in bundle:
                f = phases(tuned, h) if model.mean.numel() > 9864 else block_features(tuned, h)
                if model.mean.numel() == 9864:
                    visual = substitute(visual, f, number)
            inputs = torch.cat([visual, residual], 1)
            ref_score = reference(inputs).sigmoid() if reference is not None else None
            shared = inputs
            if "block" in bundle and model.mean.numel() > inputs.shape[1]:
                inputs = torch.cat([inputs, f], 1)
            prob = torch.stack([m(inputs).sigmoid() for m in models]).mean(0)
            if ref_score is not None:
                prob = (prob + ref_score)/2
            if experts is not None:
                ref_score, prob = prob, experts(shared, prob, router)
            elif router is not None:
                ref_score, prob = prob, router.route(shared, prob)
            if audit is not None:
                prob = torch.stack([ref_score, prob], 1)
            scores.append(prob.cpu().numpy())
    print(f"Decoded and scored {len(rows)} images in {perf_counter()-begin:.2f}s excluding weight loading")
    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    cv2.setNumThreads(1)
    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    rows = [("dataset/test/"+p, None) for p in template.image_id]
    prob = predict_zip(bundle, rows, args.batch)
    tag = f"compact_{bundle['variant']}_{bundle['mode']}_{len(bundle['seeds'])}"
    export_candidate(rows, prob, tag, args.verify)


if __name__ == "__main__":
    main()
