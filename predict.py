"""Generate the competition CSV in the sample submission's exact order."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader

from ai_detection.data import DATA_DIR
from ai_detection.images import Images
from ai_detection.models.detector import Detector


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("submissions/submission.csv"))
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["smoke"]:
        raise ValueError("Use a full training checkpoint")
    print(cfg["model"], state["epoch"], state.get("val"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Detector(cfg["model"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    with (DATA_DIR / "sample_submission.csv").open(encoding="utf-8-sig", newline="") as f:
        header, *template = csv.reader(f)
    ids = [row[0] for row in template]
    rows = [(f"dataset/test/{name}", name) for name in ids]
    with ZipFile(DATA_DIR / "test.zip") as archive:
        paths = [p for p in archive.namelist() if p.endswith(".png")]
    if (header != ["image_id", "label"] or len(ids) != 1000 or len(set(ids)) != 1000
            or sorted(paths) != sorted(path for path, _ in rows)):
        raise ValueError("Template or test archive mismatch")
    data = Images(rows, cfg["size"], archive_name="test.zip")
    predictions = []
    for images, names in DataLoader(data, batch_size=cfg["batch_size"], num_workers=2):
        with torch.autocast(device, enabled=device == "cuda"):
            logits = model(images.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite predictions")
        predictions.extend(zip(names, (logits >= 0).long().tolist(), strict=True))
    if [name for name, _ in predictions] != ids:
        raise ValueError("Prediction order mismatch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *predictions])
    print(args.output, Counter(label for _, label in predictions))


if __name__ == "__main__":
    main()
