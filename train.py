"""Train a binary image detector from the local competition archive."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ai_detection.images import Images
from ai_detection.models.detector import Detector
from ai_detection.split import load_split


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="New output directory or existing run with --resume")
    p.add_argument("--model", choices=["rgb", "residual", "dual", "compact"], default="rgb")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, help="Pause after this many epochs in this invocation")
    p.add_argument("--smoke", action="store_true", help="Use 64 training and 32 validation images")
    args = p.parse_args()
    if args.resume:
        config = json.loads((args.run / "config.json").read_text())
        vars(args).update(config)
    if args.stop_after is not None and args.stop_after < 1:
        p.error("--stop-after must be positive")
    if args.size < 64 or args.batch_size < 2 or args.workers < 0:
        p.error("size >= 64, batch-size >= 2, workers >= 0 required")
    if min(args.patience, args.epochs) < 1 or not 0 < args.lr < float("inf"):
        p.error("epochs, patience and lr must be positive")
    return args


def epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    counts = torch.zeros(4, dtype=torch.long)
    criterion = nn.BCEWithLogitsLoss()
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
                loss = criterion(logits, y.float())
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += value * len(y)
            counts += torch.bincount((2 * y + (logits.detach() >= 0).long()).cpu(), minlength=4)
            if training and step % 50 == 0:
                print(f"  batch {step}/{len(loader)} loss={loss_sum/counts.sum().item():.4f}", flush=True)
    tn, fp, fn, tp = counts.tolist()
    n = sum(counts.tolist())
    return dict(loss=loss_sum / n, accuracy=(tn + tp) / n, tn=tn, fp=fp, fn=fn, tp=tp)


def save(obj, dest):
    temp = dest.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(dest)


def main():
    args = parse_args()
    run = args.run
    runtime = ("run", "resume", "device", "workers", "stop_after")
    config = {k: v for k, v in vars(args).items() if k not in runtime}
    if not args.resume and run.exists():
        raise FileExistsError(f"{run} exists. Choose another --run or use --resume.")
    torch.manual_seed(args.seed)
    train, val = load_split()
    if args.smoke:
        train, val = train[:64], val[:32]
    split_id = hashlib.sha256(repr((train, val)).encode()).hexdigest()
    loaders = [
        DataLoader(
            Images(rows, args.size, training), batch_size=args.batch_size,
            shuffle=training, num_workers=args.workers, pin_memory=args.device == "cuda",
            persistent_workers=args.workers > 0,
        )
        for rows, training in [(train, True), (val, False)]
    ]
    print(f"{args.model} on {args.device}, train={len(train)}, val={len(val)}, output={run}", flush=True)
    model = Detector(args.model).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")
    history, best, stale = [], -1, 0
    if args.resume:
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if state["split"] != split_id or state["config"] != config:
            raise ValueError("Split or configuration changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        history, best, stale = state["history"], state["best"], state["stale"]
        print(f"Restored epoch {len(history)}, best accuracy={best:.4f}")
    else:
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(config, indent=2))

    end = min(args.epochs, len(history) + (args.stop_after or args.epochs))
    for i in range(len(history), end):
        if stale >= args.patience:
            break
        start = time.monotonic()
        torch.manual_seed(args.seed + i)
        lr = optimizer.param_groups[0]["lr"]
        train_stats = epoch(model, loaders[0], args.device, optimizer, scaler)
        valid = epoch(model, loaders[1], args.device)
        scheduler.step()
        record = dict(epoch=i+1, lr=lr, train=train_stats, val=valid, seconds=round(time.monotonic()-start, 2))
        history.append(record)
        print(json.dumps(record), flush=True)
        weights = dict(model=model.state_dict(), config=config, split=split_id, epoch=i+1)
        if valid["accuracy"] > best:
            best, stale = valid["accuracy"], 0
            save(dict(**weights, val=valid), run / "best.pt")
        else:
            stale += 1
        save(dict(**weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                  scaler=scaler.state_dict(), history=history, best=best, stale=stale), run / "last.pt")
        (run / "metrics.json").write_text(json.dumps(history, indent=2))
    print(f"Best validation accuracy: {best:.4f} ({run / 'best.pt'})")


if __name__ == "__main__":
    main()
