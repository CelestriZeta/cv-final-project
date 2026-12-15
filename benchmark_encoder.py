"""Time frozen feature extraction on-device with synthetic input, excluding decoding and heads."""
import argparse
import json
import statistics

import torch

from deep_features import ROOT, encoders, tokens


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 2 or args.batch < 1:
        parser.error("Use positive batches and at least two repetitions")
    if not torch.cuda.is_available():
        parser.error("This timing protocol requires CUDA")
    small, base = [encoders(True, flag)["dino"].eval().cuda() for flag in (False, True)]
    inputs = {s: torch.zeros(args.batch, 3, s, s, device="cuda") for s in (336, 420, 504)}
    plans = {"hybrid": [(small, 336, False), (small, 504, False), (base, 336, False)],
             "336": [(base, 336, False)], "plain": [(base, 420, False)], "spatial": [(base, 420, True)]}
    timings = {k: [] for k in plans}
    with torch.autocast("cuda"):
        for i in range(-3, args.repeats):
            for key in (list(plans) if i%2 else list(reversed(plans))):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for net, size, spatial in plans[key]:
                    tokens(net, inputs[size], spatial)
                end.record()
                end.synchronize()
                if i >= 0:
                    timings[key].append(start.elapsed_time(end)/args.batch)
    result = dict(device=torch.cuda.get_device_name(), batch=args.batch,
                  median_ms={k: statistics.median(v) for k, v in timings.items()}, samples=timings)
    print(result["median_ms"])
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "encoder_timings.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
