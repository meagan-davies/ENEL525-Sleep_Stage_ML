import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Configuration (same evaluation protocol as cnn.py: tune on fold 0 validation, then 10-fold CV)
ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR, FOLDS_FILE = ROOT / "data" / "features", ROOT / "data" / "folds.json"
OUT_DIR = ROOT / "results" / "rf_lr"
CLASSES = ["Wake", "NREM", "REM"]
SEED = 42
CHANNEL_SETS = {  # "PSG_F3" matches the CNN's single-channel control run
    "all_channels": ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"],
    "PSG_F3": ["PSG_F3"],
}
WEIGHTINGS = {"balanced": "balanced", "unweighted": None}  # class-imbalance comparison
GRIDS = {  # searched on the validation set of fold 0 only
    "logreg": {"C": [0.001, 0.01, 0.1, 1, 10]},
    "rf": {"max_depth": [None, 20], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]},
}

# All features are positive and mostly right-skewed (powers, amplitudes, ratios);
# a log transform helps the linear model and does not change the tree model.
log = FunctionTransformer(lambda X: np.log(np.clip(X, 1e-12, None)))


def build(model, weighting, **params):
    if model == "logreg":
        clf = LogisticRegression(class_weight=weighting, max_iter=5000, random_state=SEED, **params)
        return make_pipeline(log, StandardScaler(), clf)  # scaler fit on training recordings only
    clf = RandomForestClassifier(n_estimators=300, class_weight=weighting and "balanced_subsample",
                                 n_jobs=-1, random_state=SEED, **params)
    return make_pipeline(log, clf)


def load_features(recording_ids, channels):
    recordings, names = {}, None
    for rec in recording_ids:
        data = np.load(FEATURES_DIR / f"{rec}.npz")
        all_names = list(data["feature_names"])
        cols = [i for i, n in enumerate(all_names) if n.endswith(tuple("_" + ch for ch in channels))]
        recordings[rec] = (data["X"][:, cols], data["y"])
        names = [all_names[i] for i in cols]
    return recordings, names


def stack(recordings, ids):
    return np.concatenate([recordings[i][0] for i in ids]), np.concatenate([recordings[i][1] for i in ids])


# Same per-subject metrics as cnn.py (macro-averaged over the three classes)
def subject_metrics(y, pred):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro", zero_division=0),
        "recall": recall_score(y, pred, average="macro", zero_division=0),
        "f1": f1_score(y, pred, average="macro", zero_division=0),
    }


def tune(recordings, fold, model, weighting):
    Xtr, ytr = stack(recordings, fold["train"])
    Xva, yva = stack(recordings, fold["val"])
    search = []
    for values in itertools.product(*GRIDS[model].values()):
        params = dict(zip(GRIDS[model], values))
        clf = build(model, weighting, **params).fit(Xtr, ytr)
        search.append({"params": params, "val_f1": f1_score(yva, clf.predict(Xva), average="macro")})
    return max(search, key=lambda s: s["val_f1"]), search


def save_confusion_matrix(confusion, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(confusion, display_labels=CLASSES).plot(
        ax=ax[0], cmap="Blues", values_format="d", colorbar=False)
    ConfusionMatrixDisplay(confusion / confusion.sum(axis=1, keepdims=True), display_labels=CLASSES).plot(
        ax=ax[1], cmap="Blues", values_format=".2f", colorbar=False)
    ax[0].set_title("Counts")
    ax[1].set_title("Row-normalized (recall)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_importance(names, mean, std, title, path, top=20):
    order = np.argsort(mean)[-top:]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.5))
    ax.barh(np.array(names)[order], mean[order], xerr=std[order], color="#4C72B0")
    ax.set_xlabel("Drop in validation macro-F1 when shuffled")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(FOLDS_FILE) as f:
        folds = json.load(f)
    all_ids = sorted({i for fold in folds for split in ("train", "val", "test") for i in fold[split]})

    summary_rows = []
    for (set_name, channels), model, (wname, weighting) in itertools.product(
            CHANNEL_SETS.items(), GRIDS, WEIGHTINGS.items()):
        run = f"{model}_{wname}_{set_name}"
        recordings, names = load_features(all_ids, channels)

        # 1. Hyperparameter search on fold 0 validation (test data is never used)
        best, search = tune(recordings, folds[0], model, weighting)
        print(f"{run}: best {best['params']} (val F1 {best['val_f1']:.3f})")

        # 2. Cross-validation: every recording is tested once, by a model that never saw it
        subject_results, confusion = [], np.zeros((3, 3), dtype=int)
        all_true, all_pred, importances, impurity = [], [], [], []
        for fold in folds:
            Xtr, ytr = stack(recordings, fold["train"])
            clf = build(model, weighting, **best["params"]).fit(Xtr, ytr)

            for rec in fold["test"]:
                X, y = recordings[rec]
                pred = clf.predict(X)
                subject_results.append({"subject": rec, **subject_metrics(y, pred)})
                confusion += confusion_matrix(y, pred, labels=[0, 1, 2])
                all_true.append(y); all_pred.append(pred)

            # Feature importance for the main RF: permutation on this fold's validation recordings
            if model == "rf" and wname == "balanced":
                Xva, yva = stack(recordings, fold["val"])
                perm = permutation_importance(clf, Xva, yva, scoring="f1_macro", n_repeats=3,
                                              random_state=SEED, n_jobs=-1)
                importances.append(perm.importances_mean)
                impurity.append(clf[-1].feature_importances_)

        # 3. Average over subjects (as in cnn.py) + pooled per-class report
        summary = {m: {"mean": float(np.mean([r[m] for r in subject_results])),
                       "std": float(np.std([r[m] for r in subject_results]))}
                   for m in ["accuracy", "precision", "recall", "f1"]}
        per_class = classification_report(np.concatenate(all_true), np.concatenate(all_pred),
                                          target_names=CLASSES, output_dict=True, zero_division=0)
        output = {"channels": channels, "best_params": best, "search": search, "summary": summary,
                  "per_class_pooled": per_class, "confusion_matrix": confusion.tolist(),
                  "subjects": subject_results}

        if importances:
            imp_mean, imp_std = np.mean(importances, axis=0), np.std(importances, axis=0)
            output["feature_importance"] = sorted(
                ({"feature": n, "permutation_mean": float(m), "permutation_std": float(s), "impurity_mean": float(i)}
                 for n, m, s, i in zip(names, imp_mean, imp_std, np.mean(impurity, axis=0))),
                key=lambda r: -r["permutation_mean"])
            save_importance(names, imp_mean, imp_std, f"{run}: permutation importance (mean ± std over folds)",
                            OUT_DIR / f"{run}_feature_importance.png")

        save_confusion_matrix(confusion, f"{run} (test, pooled over {len(folds)} folds)",
                              OUT_DIR / f"{run}_confusion_matrix.png")
        with open(OUT_DIR / f"{run}_results.json", "w") as f:
            json.dump(output, f, indent=2)

        summary_rows.append((run, summary, per_class))
        print("  " + ", ".join(f"{m} {s['mean']:.3f} ± {s['std']:.3f}" for m, s in summary.items()))

    # Summary table (mean ± std over test recordings; per-class F1 pooled over all test epochs)
    print(f"\n{'run':<32}{'accuracy':>16}{'macro-F1':>16}" + "".join(f"{c + ' F1':>9}" for c in CLASSES))
    for run, s, pc in summary_rows:
        print(f"{run:<32}{s['accuracy']['mean']:>9.3f} ± {s['accuracy']['std']:.3f}"
              f"{s['f1']['mean']:>9.3f} ± {s['f1']['std']:.3f}"
              + "".join(f"{pc[c]['f1-score']:>9.3f}" for c in CLASSES))
    print(f"\nSaved results to {OUT_DIR.relative_to(ROOT)}/")
