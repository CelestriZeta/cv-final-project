"""Fit and compare image-level texture classifiers under processing shifts."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from threadpoolctl import threadpool_limits

from ai_detection.data import DATA_DIR
from ai_detection.split import load_split
from stress import paired_rows
from texture_model import augmented, columns, forest, metrics


def read_view(root, kind, rows, names):
    data = pd.read_csv(root / f"stress_{kind}.csv", index_col="path")
    if data.index.tolist() != [p for p, _ in rows] or data.columns.tolist() != list(names):
        raise ValueError(f"Mismatched paths or columns in {kind}")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"Invalid features in {kind}")
    return data


def compare(model, val, views):
    report = {}
    clean = pd.Series(model.predict(views["full"]), index=views["full"].index)
    for key, frame in views.items():
        predicted = model.predict(frame)
        result = metrics(val.loc[frame.index, "label"], predicted)
        if key in ("jpeg", "resize", "blur", "chain", "double"):
            result["flips"] = int((clean.loc[frame.index].to_numpy() != predicted).sum())
        report[key] = result
    return report


def main():
    root = Path("outputs")
    data = pd.read_csv(root / "distribution.csv").set_index("path")
    if not data.index.is_unique:
        raise ValueError("Duplicate image paths")
    train, val = load_split()
    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    test_ids = ("dataset/test/" + template.image_id).tolist()
    if len(test_ids) != 1000 or len(set(test_ids)) != 1000:
        raise ValueError("Unexpected template")
    for name, rows in (("train", train), ("val", val)):
        block = data[data.split == name]
        if list(zip(block.index, block.label)) != rows:
            raise ValueError("Split mismatch")
    if data[data.split == "test"].index.tolist() != test_ids:
        raise ValueError("Test image order mismatch")
    base = augmented(data)
    names = columns(base, "robust")
    base = base[names]
    x = base.loc[[p for p, _ in train]]
    y = np.array([y for _, y in train])
    paired = paired_rows(val)
    views = {"full": base.loc[[p for p, _ in val]],
             "clean": base.loc[[p for p, _ in paired]]}
    for kind in ("jpeg", "resize", "blur"):
        views[kind] = read_view(root, kind, paired, names)
    views["chain"] = read_view(root, "chain", paired_rows(val, True), names)
    views["double"] = read_view(root, "double", paired_rows(val, True), names)
    cutoff = data.loc[x.index, "flat512"].quantile(.75)
    views["smooth"] = views["full"].loc[data.loc[views["full"].index, "flat512"] > cutoff]
    # Reproduce the diagnostic subset from texture_model.py. The domain score
    # is used only to select rows for reporting, never as a classifier input.
    stats = ["brightness", "contrast", "saturation", "edge512", "high512", "flat512"]
    source = forest().fit(data.loc[list(x.index) + test_ids[::2], stats],
                          [0]*len(x) + [1]*len(test_ids[::2]))
    score = source.predict_proba(data.loc[views["full"].index, stats])[:, 1]
    views["shifted"] = views["full"].iloc[np.argsort(score)[-400:]]
    aug = read_view(root, "aug", train, names)
    mixed = read_view(root, "mixed", train, names)
    fit_x, fit_y = pd.concat([x, aug], ignore_index=True), np.tile(y, 2)
    baseline = joblib.load(root / "robust.joblib")
    boosting = HistGradientBoostingClassifier(
        learning_rate=.08, max_iter=180, max_leaf_nodes=23, l2_regularization=2.,
        early_stopping=False, random_state=42)
    ensemble = VotingClassifier([("trees", forest()), ("boost", boosting)], voting="soft")
    ensemble.fit(fit_x, fit_y)
    reports = {}
    reports["single_aug"] = compare(ensemble, data, views)
    # Refit both classifiers with three equally weighted views of each training image.
    ensemble.fit(pd.concat([x, aug, mixed], ignore_index=True), np.tile(y, 3))
    for name, model in [("original", baseline), *ensemble.named_estimators_.items(), ("ensemble", ensemble)]:
        reports[name] = compare(model, data, views)
    for name, results in reports.items():
        print(name, {k: round(r["accuracy"], 5) for k, r in results.items()}, flush=True)
    joblib.dump(ensemble, root / "augmented.joblib", compress=3)
    (root / "augmented_report.json").write_text(json.dumps(reports, indent=2))
    # Separate candidate for local review. No network or submission step.
    model = joblib.load(root / "augmented.joblib")
    test = base.loc[test_ids]
    labels = model.predict(test)
    if not np.array_equal(labels, ensemble.predict(test)) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid predictions after reload")
    template.assign(label=labels).to_csv(root / "augmented_candidate.csv", index=False)
    print("Predicted AI:", int(labels.sum()))


if __name__ == "__main__":
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    with threadpool_limits(limits=4, user_api="openmp"):
        main()
