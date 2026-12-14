"""Re-evaluate a full training checkpoint on its original validation split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ai_detection.images import Images
from ai_detection.models.detector import Detector
from ai_detection.split import load_split


def summarize(logits, labels):
    prediction = (logits >= 0).long()
    errors = prediction != labels
    confidence = logits.abs().sigmoid()
    matrix = torch.bincount(2 * labels + prediction, minlength=4).reshape(2, 2)
    result = {"accuracy": (~errors).sum().item() / len(labels), "matrix": matrix.tolist()}
    for i, name in enumerate(("real", "ai")):
        tp = matrix[i, i].item()
        actual = matrix[i].sum().item()
        predicted = matrix[:, i].sum().item()
        result[name] = dict(precision=tp / max(predicted, 1), recall=tp / max(actual, 1),
                            f1=2 * tp / max(actual + predicted, 1))
    for low, high in [(0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        mask = (confidence >= low) & (confidence < high)
        result[f"confidence_from_{low}"] = dict(n=mask.sum().item(), errors=errors[mask].sum().item())
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    train, val = load_split()
    if hashlib.sha256(repr((train, val)).encode()).hexdigest() != state["split"]:
        raise ValueError("Expected a checkpoint from the full current split")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Detector(config["model"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    loader = DataLoader(Images(val, config["size"]), batch_size=config["batch_size"], num_workers=2)
    scores, labels = [], []
    for x, y in loader:
        with torch.autocast(device, enabled=device == "cuda"):
            scores.append(model(x.to(device)).float().cpu())
        labels.append(y)
    logits = torch.cat(scores)
    report = summarize(logits, torch.cat(labels))
    with args.checkpoint.with_suffix(".val.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "logit"])
        for (path, label), score in zip(val, logits.tolist(), strict=True):
            writer.writerow([path, label, score])
    report.update(epoch=state["epoch"], device=device)
    print(json.dumps(report, indent=2))
    args.checkpoint.with_suffix(".eval.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
