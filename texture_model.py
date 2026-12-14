"""Train pixel-only texture models. Domain classification is diagnostic only."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score

from ai_detection.data import DATA_DIR
from ai_detection.split import load_split


def descriptors(frame):
    # Compare derivative scales to reduce sensitivity to absolute contrast.
    base = frame.filter(regex=r"^s(512|224)c").copy()
    ratios = {}
    for size in (512, 224):
        for c in range(4):
            prefix = f"s{size}c{c}d"
            for order in (2, 3):
                for stat in ("mean", "std"):
                    ratios[f"{prefix}{order}{stat}_ratio"] = (
                        base[f"{prefix}{order}{stat}"] / (base[f"{prefix}1{stat}"] + 1e-6)
                    )
    return pd.concat([base, pd.DataFrame(ratios)], axis=1)


def metrics(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced=float(balanced_accuracy_score(y, pred)),
                matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def chroma_ratios(base):
    """Per-channel derivative statistics relative to the same grayscale statistic."""
    result = {}
    for size in (512, 224):
        for c in (1, 2, 3):
            for stat in ("mean", "std", "le0", "le1", "le3", "le7", "le15"):
                for order in (1, 2, 3):
                    k = f"s{size}c{c}d{order}{stat}"
                    gray = f"s{size}c0d{order}{stat}"
                    result[k + "_color"] = base[k] / (base[gray] + 1e-4)
    return pd.DataFrame(result)


def forest(seed=42):
    return ExtraTreesClassifier(n_estimators=256, random_state=seed, min_samples_leaf=3, n_jobs=4)


def augmented(frame):
    base = descriptors(frame)
    return pd.concat([base, chroma_ratios(base)], axis=1)


def columns(frame, mode):
    if mode.startswith("single"):
        return [n for n in frame if n.startswith("s" + mode[-3:]) and not n.endswith("_color")]
    if mode == "relative":
        return frame.filter(regex="_ratio$").columns
    if mode == "robust":
        return frame.filter(regex="(_ratio|_color)$").columns
    if mode == "multi":
        return [n for n in frame if not n.endswith("_color")]
    if mode == "combined":
        return frame.columns
    raise ValueError(mode)


def main():
    output = Path("outputs")
    data = pd.read_csv(output / "distribution.csv")
    if len(data) != 9000 or data.drop(columns="label").isna().any().any():
        raise ValueError("Incomplete feature cache. Finish distribution.py first.")
    train, val, test = [data[data.split == name].reset_index(drop=True)
                        for name in ("train", "val", "test")]
    for frame, expected in zip((train, val), load_split()):
        if list(zip(frame.path, frame.label)) != expected:
            raise ValueError("Feature rows do not match the fixed split")
    template = pd.read_csv(DATA_DIR / "sample_submission.csv")
    if len(test) != 1000 or test.path.tolist() != ("dataset/test/" + template.image_id).tolist():
        raise ValueError("Test order mismatch")
    rgb = pd.read_csv(output / "rgb224/best.val.csv")
    if not rgb.path.equals(val.path) or not np.array_equal(rgb.label, val.label):
        raise ValueError("Validation mapping mismatch")

    # Predict data source using only coarse image statistics. Hold out all validation
    # and half the test images. Never pass this score into a real/AI classifier.
    cols = ["brightness", "contrast", "saturation", "edge512", "high512", "flat512"]
    source = forest().fit(pd.concat([train[cols], test.iloc[::2][cols]]),
                          [0]*len(train) + [1]*len(test.iloc[::2]))
    likeness = source.predict_proba(val[cols])[:, 1]
    held = source.predict_proba(test.iloc[1::2][cols])[:, 1]
    subset = np.argsort(likeness)[-400:]
    report = dict(domain_auc=roc_auc_score([0]*len(val)+[1]*len(held), np.r_[likeness, held]))
    report["means"] = data.groupby("split")[["kb", *cols, "high224"]].mean().to_dict("index")
    x, v, t = map(augmented, (train, val, test))
    cutoff = train.flat512.quantile(.75)
    rough = train.flat512 <= cutoff
    smooth = val.flat512 > cutoff
    report["stress"] = dict(cutoff=cutoff, n_train=int(rough.sum()), n_val=int(smooth.sum()),
                            test_fraction=float((test.flat512 > cutoff).mean()))
    weak = val.block512 <= 1.04
    report["block_rates"] = {
        "train": train.groupby("label").block512.apply(lambda s: (s > 1.04).mean()).to_dict(),
        "val": float((~weak).mean()), "test": float((test.block512 > 1.04).mean())
    }
    for mode in ("rgb", "single512", "single224", "multi", "relative", "combined", "robust"):
        if mode == "rgb":
            pred = (rgb.logit.to_numpy() >= 0).astype(int)
        else:
            names = columns(x, mode)
            model = forest().fit(x[names], train.label.astype(int))
            pred = model.predict(v[names])
            if mode in ("multi", "combined", "robust"):
                joblib.dump(model, output / f"{mode}.joblib", compress=3)
                probs = model.predict_proba(t[names])[:, 1]
                pd.DataFrame({"image_id": template.image_id, "p_ai": probs}).to_csv(
                    output / f"{mode}_scores.csv", index=False)
                if mode == "robust":
                    # Keep this local candidate separate from the submitted RGB baseline.
                    template.assign(label=(probs > .5).astype(int)).to_csv(
                        output / "robust_candidate.csv", index=False)
                report[mode+"_test_positive_fraction"] = float((probs > .5).mean())
                probe = forest().fit(pd.concat([x[names], t.iloc[::2][names]]), [0]*len(x)+[1]*len(t.iloc[::2]))
                report[mode+"_domain_auc"] = roc_auc_score(
                    [0]*len(v)+[1]*len(held), probe.predict_proba(pd.concat([v[names], t.iloc[1::2][names]]))[:, 1])
                report["stress"][mode] = {}
                for seed in (42, 17, 91):
                    restricted = forest(seed).fit(x.loc[rough, names], train.label[rough])
                    report["stress"][mode][seed] = metrics(
                        val.label[smooth], restricted.predict(v.loc[smooth, names]))
        report[mode] = dict(full=metrics(val.label, pred),
                            weak_block=metrics(val.label[weak], pred[weak]),
                            shifted=metrics(val.label.iloc[subset], pred[subset]))
        print(mode, report[mode], flush=True)
    print("Domain AUC", report["domain_auc"])
    (output / "texture_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
