"""Member 10 diabetes classification experiment. Run with Python 3.12."""
from collections import Counter
from functools import partial
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, fbeta_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SEED = 123
HEADERS = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    "Age": "Age",
    "Outcome / Target": "Outcome",
}
CLINICAL = list(HEADERS.values())[:-1]
ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
TARGET = "Outcome"
MISSING = {"?", "n/a", "missing", "null", "none", "-999", ""}
TARGET_MAP = dict.fromkeys(["1", "true", "pos", "positive", "yes"], 1)
TARGET_MAP.update(dict.fromkeys(["0", "false", "neg", "negative", "no"], 0))
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
UNITS = {"Glucose": "mg/dl", "BloodPressure": "mmhg", "BMI": "kg/m2"}
FLARE = sns.color_palette("flare", 9)
CMAP = sns.color_palette("flare", as_cmap=True)
DIVERGING = LinearSegmentedColormap.from_list(
    "flare_diverging", [FLARE[-1], "#fffaf4", FLARE[0]]
)
CLASS_COLORS = [FLARE[0], FLARE[-1]]


def decode(value, column, audit, target_spellings):
    """Decode one cell with explicit failure on unfamiliar tokens."""
    if pd.isna(value) or str(value).strip().casefold() in MISSING:
        audit["missing_markers"] += 1
        return np.nan
    if not isinstance(value, str):
        return float(value)
    token = value.strip().casefold()
    audit["recovered_text"] += 1
    if column == TARGET:
        target_spellings[value] += 1
        return TARGET_MAP[token]
    if token == "zero":
        return 0.0
    token = token.strip("\"'").strip().replace(",", ".")
    if column in UNITS and token.endswith(UNITS[column]):
        token = token.removesuffix(UNITS[column]).strip()
    if not re.fullmatch(NUMBER, token):
        raise ValueError(f"Unrecognized cell {value!r} in {column}")
    return float(token)


def read_data():
    raw = pd.read_excel(WORKBOOK, sheet_name="Data", skiprows=1, keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    assert set(raw.columns) == set(HEADERS)
    raw = raw.rename(columns=HEADERS)
    recovered, audit, spellings = {}, {}, Counter()
    for column in [*CLINICAL, TARGET]:
        counts = {"recovered_text": 0, "missing_markers": 0}
        recovered[column] = [decode(v, column, counts, spellings) for v in raw[column]]
        audit[column] = counts
        print(column, counts, flush=True)
    df = pd.DataFrame(recovered)
    assert df[TARGET].notna().all() and set(df[TARGET].unique()) == {0, 1}
    df[TARGET] = df[TARGET].astype(int)
    recovered_total = sum(x["recovered_text"] for x in audit.values())
    missing_total = sum(x["missing_markers"] for x in audit.values())
    assert (recovered_total, audit[TARGET]["recovered_text"], len(spellings), missing_total) == (
        722, 326, 10, 157
    )
    clean = df.drop_duplicates().reset_index(drop=True)
    remaining = int(clean.duplicated().sum())
    assert (len(df), len(clean), remaining) == (776, 768, 0)
    print("Deduplicated 776 -> 768 (8 removed, 0 remaining)", flush=True)
    return clean, {
        "per_column": audit, "total_recovered_text": recovered_total,
        "feature_text_recovered": recovered_total - audit[TARGET]["recovered_text"],
        "target_text_recovered": audit[TARGET]["recovered_text"],
        "target_spellings": dict(spellings), "total_missing_markers": missing_total,
        "rows_before": len(df), "rows_after": len(clean),
        "duplicates_removed": len(df) - len(clean), "duplicates_remaining": remaining,
    }


def mask_clinical(X):
    """Mask invalid values on a copy. Legitimate zero pregnancies are kept."""
    masked = X.copy()
    masked[ZERO_COLUMNS] = masked[ZERO_COLUMNS].mask(masked[ZERO_COLUMNS].eq(0))
    masked["Age"] = masked["Age"].where(masked["Age"].between(18, 100))
    return masked


class MaskAndFlag(TransformerMixin, BaseEstimator):
    """Learn the indicator schema only from the rows provided to fit."""
    def fit(self, X, y=None):
        masked = mask_clinical(X)
        self.feature_names_in_ = X.columns.to_numpy()
        self.n_features_in_ = X.shape[1]
        self.flagged_ = list(masked.columns[masked.isna().any()])
        return self

    def transform(self, X):
        check_is_fitted(self, "flagged_")
        masked = mask_clinical(X)
        for column in self.flagged_:
            masked[f"{column}_missing_flag"] = masked[column].isna().astype(int)
        return masked

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "flagged_")
        return np.array([*self.feature_names_in_, *(f"{c}_missing_flag" for c in self.flagged_)])


def pipeline(estimator):
    return Pipeline([
        ("mask", MaskAndFlag()),
        ("impute", KNNImputer(n_neighbors=9, keep_empty_features=True).set_output(transform="pandas")),
        ("model", estimator),
    ])


def y_counts(y):
    return {str(c): int((y == c).sum()) for c in (0, 1)}


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, facecolor="white")
    plt.close(fig)


def class_chart(y, splits):
    groups = [("All data", y)]
    for name, (_, _, train, test) in splits.items():
        groups.extend([(f"{name}\nTrain", train), (f"{name}\nTest", test)])
    fig, ax = plt.subplots(figsize=(10.4, 4.8), layout="constrained")
    x = np.arange(len(groups))
    for cls, offset in [(0, -.19), (1, .19)]:
        counts = [y_counts(values)[str(cls)] for _, values in groups]
        bars = ax.bar(x + offset, counts, width=.34, color=CLASS_COLORS[cls])
        ax.bar_label(bars, labels=[f"{n}\n{n/len(v):.1%}" for n, (_, v) in zip(counts, groups)],
                     padding=4, fontsize=9, linespacing=1.1)
    ax.set(xticks=x, xticklabels=[f"{name}\nn={len(v)}" for name, v in groups],
           ylim=(0, 620), ylabel="Records")
    ax.set_title("Class balance across the two stratified splits", loc="left", pad=12)
    fig.legend(handles=ax.containers[:2], labels=["0  Negative", "1  Positive"],
               loc="outside upper right", ncol=2, frameon=False)
    save(fig, "eda_01_class_balance.png")


def descriptive_charts(X, y):
    desc = mask_clinical(X).assign(Outcome=y)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for col, ax in zip(CLINICAL, axes.flat):
        sns.violinplot(data=desc, x=TARGET, y=col, hue=TARGET, palette=dict(enumerate(CLASS_COLORS)),
                       inner="quart", cut=0, legend=False, ax=ax, linewidth=1)
        ax.set(title="Diabetes pedigree function" if col == CLINICAL[6] else col,
               xlabel="", ylabel="")
        ax.set_xticks([0, 1], ["0  Negative", "1  Positive"])
    fig.suptitle("Clinical distributions by outcome · observed values", fontsize=16)
    save(fig, "eda_02_outcome_violins.png")

    corr = desc.corr()
    short = {"DiabetesPedigreeFunction": "Pedigree function", "SkinThickness": "Skin thickness",
             "BloodPressure": "Blood pressure"}
    fig, ax = plt.subplots(figsize=(9.0, 7.5), layout="constrained")
    sns.heatmap(corr.rename(index=short, columns=short), vmin=-1, vmax=1, cmap=DIVERGING,
                annot=True, fmt=".2f", square=True, linewidths=.5, ax=ax,
                cbar_kws={"label": "Pearson r", "shrink": .8})
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.tick_params(axis="y", rotation=0)
    ax.set_title("Pearson correlations · pairwise observed values", pad=14)
    save(fig, "eda_03_pearson_matrix.png")

    ranks = corr[TARGET].drop(TARGET).sort_values(key=lambda s: s.abs())
    fig, ax = plt.subplots(figsize=(8.1, 4.75), layout="constrained")
    bars = ax.barh([short.get(c, c) for c in ranks.index], ranks.to_numpy(), color=FLARE[1:])
    ax.bar_label(bars, labels=[f"{r:+.3f}" for r in ranks], padding=5)
    ax.axvline(0, color="#4d3942", linewidth=.9)
    ax.set(xlim=(min(-.08, ranks.min() - .08), max(.10, ranks.max() + .08)),
           xlabel="Pearson r with outcome")
    ax.set_title("Clinical features ranked by absolute correlation", loc="left", pad=10)
    save(fig, "eda_04_target_correlation.png")
    return desc


LABEL_METRICS = {
    "recall": partial(recall_score, zero_division=0),
    "f1": partial(f1_score, zero_division=0),
    "precision": partial(precision_score, zero_division=0),
    "f2": partial(fbeta_score, beta=2, zero_division=0),
    "balanced_accuracy": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
    "accuracy": accuracy_score,
}


def measure(y, pred, prob):
    scores = {key: float(LABEL_METRICS[key](y, pred)) for key in ("recall", "f1")}
    scores.update(pr_auc=float(average_precision_score(y, prob)),
                  roc_auc=float(roc_auc_score(y, prob)))
    scores.update({key: float(metric(y, pred)) for key, metric in list(LABEL_METRICS.items())[2:]})
    return scores


def evaluate(model, X, y):
    pred = model.predict(X)
    return measure(y, pred, model.predict_proba(X)[:, 1]), pred


def stats(values):
    return {key: {"mean": float(np.mean([row[key] for row in values])),
                  "std": float(np.std([row[key] for row in values])),
                  "folds": [row[key] for row in values]} for key in values[0]}


def cv_diagnostics(template, X, y, cv, increments=()):
    train_scores, valid_scores = [], []
    curve = {n: {"train": [], "validation": []} for n in increments}
    for train, valid in cv.split(X, y):
        A, B, a, b = X.iloc[train], X.iloc[valid], y.iloc[train], y.iloc[valid]
        fitted = clone(template).fit(A, a)
        train_scores.append(evaluate(fitted, A, a)[0])
        valid_scores.append(evaluate(fitted, B, b)[0])
        if not increments:
            continue
        pre = fitted[:-1]
        a_features, b_features = pre.transform(A), pre.transform(B)
        for n in increments:
            # Each checkpoint changes only tree count and sees only fold-training rows.
            model = clone(template[-1]).set_params(n_estimators=n)
            if n == fitted[-1].get_params()["n_estimators"]:
                model = fitted[-1]
            else:
                model.fit(a_features, a)
            curve[n]["train"].append(float(recall_score(a, model.predict(a_features), zero_division=0)))
            curve[n]["validation"].append(float(recall_score(b, model.predict(b_features), zero_division=0)))
    return {"train": stats(train_scores), "validation": stats(valid_scores)}, [
        {"trees": n, "train_recall": float(np.mean(item["train"])),
         "validation_recall": float(np.mean(item["validation"])),
         "train_recall_folds": item["train"], "validation_recall_folds": item["validation"]}
        for n, item in curve.items()
    ]


def diagnostics(descriptive_test, y, pred):
    groups = {}
    for label, truth, prediction in [("FN", 1, 0), ("FP", 0, 1), ("TP", 1, 1), ("TN", 0, 0)]:
        observed = descriptive_test.loc[(y.to_numpy() == truth) & (pred == prediction), CLINICAL]
        means = observed.mean()
        groups[label] = {
            "n": len(observed),
            "features": {col: {"mean": None if pd.isna(means[col]) else float(means[col]),
                                "observed_n": int(observed[col].count())} for col in CLINICAL},
        }
    return groups


def evaluation_record(model, train, test, descriptive_test, cv_scores):
    X_train, y_train = train
    X_test, y_test = test
    test_scores, pred = evaluate(model, X_test, y_test)
    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    names = model[:-1].get_feature_names_out().tolist()
    assert names[:len(CLINICAL)] == CLINICAL and all(
        n.removesuffix("_missing_flag") in CLINICAL for n in names[len(CLINICAL):]
    )
    assert names == list(model[-1].feature_names_in_)
    return {
        "test_scores": test_scores,
        "refit_train_scores": evaluate(model, X_train, y_train)[0],
        "cv_scores": cv_scores,
        "cv_minus_test": {key: cv_scores["validation"][key]["mean"] - score
                          for key, score in test_scores.items()},
        "confusion_counts": dict(zip(("TN", "FP", "FN", "TP"), matrix.ravel().tolist())),
        "confusion_matrix": matrix.tolist(),
        "feature_importance": dict(zip(names, model[-1].feature_importances_.astype(float).tolist())),
        "observed_error_profiles": diagnostics(descriptive_test, y_test, pred),
    }


def model_specs():
    return {
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), {
            "model__n_estimators": randint(80, 251),
            "model__max_depth": [None, 3, 5, 7, 10, 14],
            "model__max_features": ["sqrt", "log2", .6, .9],
            "model__min_samples_leaf": randint(1, 13),
            "model__class_weight": [None, "balanced", {0: 1, 1: 2}, {0: 1, 1: 3}],
        }),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1), {
            "model__n_estimators": randint(65, 241),
            "model__max_depth": randint(2, 7),
            "model__learning_rate": loguniform(.018, .19),
            "model__subsample": uniform(.67, .33),
            "model__colsample_bytree": uniform(.65, .35),
            "model__min_child_weight": randint(1, 8),
            "model__scale_pos_weight": uniform(1, 2.5),
            "model__reg_lambda": loguniform(.2, 8),
        }),
    }


def run_models(splits, desc):
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, (X_train, X_test, y_train, y_test) in splits.items():
        models = {}
        results[name] = {"train_n": len(y_train), "test_n": len(y_test),
                         "train_classes": y_counts(y_train), "test_classes": y_counts(y_test),
                         "models": models}
        for label, (estimator, space) in model_specs().items():
            print(f"Fitting {name} {label} (125 search fits)", flush=True)
            base = pipeline(estimator)
            base_cv, _ = cv_diagnostics(base, X_train, y_train, cv)
            train, test = (X_train, y_train), (X_test, y_test)
            descriptive_test = desc.loc[X_test.index]
            default = evaluation_record(clone(base).fit(*train), train, test, descriptive_test, base_cv)
            search = RandomizedSearchCV(
                base, space, n_iter=25, cv=cv, scoring="recall", n_jobs=1,
                random_state=SEED, return_train_score=True, error_score="raise",
            ).fit(*train)
            winner = search.best_index_
            selected = search.cv_results_["params"][winner]
            tuned = search.best_estimator_
            max_trees = selected["model__n_estimators"]
            points = np.unique(np.linspace(1, max_trees, 9, dtype=int)).tolist()
            tuned_cv, curve = cv_diagnostics(clone(base).set_params(**selected), X_train, y_train, cv, points)
            for side, subset in [("train", "train"), ("test", "validation")]:
                from_search = {
                    "mean": float(search.cv_results_[f"mean_{side}_score"][winner]),
                    "std": float(search.cv_results_[f"std_{side}_score"][winner]),
                    "folds": [float(search.cv_results_[f"split{i}_{side}_score"][winner]) for i in range(5)],
                }
                assert np.allclose(from_search["folds"], tuned_cv[subset]["recall"]["folds"])
                tuned_cv[subset]["recall"] = from_search
            models[label] = {
                "default": default,
                "tuned": evaluation_record(tuned, train, test, descriptive_test, tuned_cv),
                "best_index": int(winner),
                "best_params": selected,
                "convergence": curve,
            }
    return results


def model_charts(results):
    models = list(model_specs())
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7), layout="constrained")
    max_count = max(np.asarray(m["tuned"]["confusion_matrix"]).max()
                    for result in results.values() for m in result["models"].values())
    for (split, details), row in zip(results.items(), axes):
        for label, ax in zip(models, row):
            matrix = details["models"][label]["tuned"]["confusion_matrix"]
            sns.heatmap(matrix, annot=True, fmt="d", cmap=CMAP, vmin=0, vmax=max_count,
                        square=True, cbar=False, linewidths=1,
                        xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
            ax.set(title=f"{label} · {split}", xlabel="Predicted", ylabel="Actual")
            ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Tuned models · held-out confusion matrices", fontsize=16)
    save(fig, "model_01_tuned_confusion.png")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), layout="constrained", sharey=True)
    for (split, details), row in zip(results.items(), axes):
        for label, ax in zip(models, row):
            curve = pd.DataFrame(details["models"][label]["convergence"])
            for key, color, marker in [("train", FLARE[-1], "o"), ("validation", FLARE[0], "s")]:
                ax.plot(curve["trees"], curve[f"{key}_recall"], label=key.capitalize(),
                        color=color, marker=marker, markersize=4, linewidth=2)
            ax.set(title=f"{label} · {split}", xlabel="Number of trees", ylabel="Recall", ylim=(0, 1.05))
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Convergence across tree counts · mean recall over five folds", fontsize=15)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right",
               ncols=2, frameon=False)
    save(fig, "model_02_train_validation_convergence.png")

    for split, details in results.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
        for label, ax in zip(models, axes):
            importance = pd.Series(details["models"][label]["tuned"]["feature_importance"]).sort_values()
            colors = [FLARE[6] if n.endswith("_missing_flag") else FLARE[1] for n in importance.index]
            ax.barh(importance.index, importance.to_numpy(), color=colors)
            ax.tick_params(axis="y", labelsize=8)
            ax.set(title=label, xlabel="Normalized native importance")
        fig.suptitle(f"Tuned feature importance · {split} split", fontsize=15)
        save(fig, f"model_03_importance_{split.replace('/', '_')}.png")


def main():
    sns.set_theme(style="whitegrid", context="notebook")
    FIGURES.mkdir(exist_ok=True)
    clean, audit = read_data()
    X, y = clean[CLINICAL], clean[TARGET]
    splits = {label: train_test_split(X, y, test_size=size, stratify=y, random_state=SEED)
              for label, size in [("78/22", .22), ("68/32", .32)]}
    assert [(len(a), len(b)) for a, b, _, _ in splits.values()] == [(599, 169), (522, 246)]
    class_chart(y, splits)
    desc = descriptive_charts(X, y)
    results = run_models(splits, desc)
    model_charts(results)
    summary = {
        "config": {"seed": SEED, "knn_neighbors": 9, "cv_folds": 5, "n_iter": 25,
                   "search_scoring": "recall", "pr_auc_definition": "average precision",
                   "decision_threshold": "estimator default", "figure_dpi": 300},
        "cleaning": audit, "overall_classes": y_counts(y),
        "descriptive_observed_counts": desc.count().to_dict(),
        "splits": results,
    }
    (ROOT / "results_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Wrote results_summary.json and 8 figures.", flush=True)


if __name__ == "__main__":
    main()
