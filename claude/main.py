"""Recall and F1 for diabetes detection: RF vs XGBoost, KNN(k=9) + flags.

Pipeline of the script
----------------------
1. ``read_workbook`` recovers the ``Data`` sheet: 722 text cells (396
   feature + 326 outcome in 10 spellings) and 157 missing markers to
   NaN. ``deduplicate`` then drops 8 exact duplicates (776 -> 768).
2. ``eda_*`` functions draw four ``flare`` charts from a masked
   descriptive copy that never reaches a model.
3. Stratified 78/22 and 68/32 splits, seed 123.
4. ``model_pipeline``: ``MaskAndFlag -> KNNImputer(9) -> classifier``,
   fitted on training rows or CV training folds only. ``MaskAndFlag``
   turns biological zeros and impossible ages into NaN and adds a
   ``<col>_missing_flag`` for every column that has missing values in
   the rows it was fitted on.
5. ``RandomizedSearchCV`` (25 draws, 5-fold stratified) maximises
   recall; diagnostics follow.

Run ``python3 main.py``.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

CFG = {
    "seed": 123,
    "splits": (("78/22", 0.22), ("68/32", 0.32)),
    "folds": 5,
    "n_iter": 25,
    "k": 9,
    "inner_share": 0.20,
    "perm_repeats": 10,
    "dpi": 300,
    "palette": "flare",
}
SEED = CFG["seed"]
HOME = Path(__file__).resolve().parent
WORKBOOK = HOME.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGS = HOME / "figures"
OUT = HOME / "results_summary.json"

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
TARGET = "Outcome"
FEATURES = [h for h in HEADERS.values() if h != TARGET]
ZERO_IS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]
AGE_BOUNDS = (18.0, 100.0)
MISSING_STRINGS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
OUTCOME_MAP = {
    "1": 1,
    "yes": 1,
    "pos": 1,
    "positive": 1,
    "true": 1,
    "0": 0,
    "no": 0,
    "neg": 0,
    "negative": 0,
    "false": 0,
}
FLARE = sns.color_palette("flare", 8)
NEG, POS = FLARE[0], FLARE[6]  # warm peach for 0, deep magenta for 1

CV_SCORING = {
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "precision": "precision",
}
ORDER = (
    "recall",
    "f1",
    "pr_auc",
    "roc_auc",
    "precision",
    "f2",
    "balanced_accuracy",
    "mcc",
    "accuracy",
)
SEARCH = {
    "RandomForest": {
        "clf__n_estimators": randint(150, 601),
        "clf__max_depth": [3, 4, 6, 8, 12, None],
        "clf__min_samples_leaf": randint(1, 12),
        "clf__max_features": ["sqrt", 0.4, 0.7],
        "clf__class_weight": ["balanced", "balanced_subsample", None],
        "clf__criterion": ["gini", "entropy"],
    },
    "XGBoost": {
        "clf__n_estimators": randint(100, 501),
        "clf__max_depth": randint(2, 7),
        "clf__learning_rate": loguniform(0.01, 0.25),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.5, 0.5),
        "clf__min_child_weight": randint(1, 10),
        "clf__gamma": uniform(0.0, 1.5),
        "clf__scale_pos_weight": uniform(1.0, 2.5),
    },
}


def r4(v: float) -> float:
    return round(float(v), 4)


def to_json(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return r4(v)
    return v


def tally(y: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in y.value_counts().sort_index().items()}


# ---------------------------------------------------------------------------
# 1. Workbook recovery
# ---------------------------------------------------------------------------
def is_numeric(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def recover_feature(col: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    num = col.map(is_numeric)
    text = col[~num].astype(str).str.strip()
    marker = text.str.lower().isin(MISSING_STRINGS)
    values = pd.to_numeric(
        text[~marker]
        .str.strip("\"'")
        .str.replace(r"\s*(mg/dl|mmhg|kg/m2)$", "", case=False, regex=True)
        .str.replace(",", ".", regex=False)
        .str.replace(r"^zero$", "0", case=False, regex=True),
        errors="raise",
    )
    out = pd.Series(np.nan, index=col.index, name=col.name)
    out[num] = col[num].astype(float)
    out[values.index] = values
    sentinel = out.eq(-999)
    out[sentinel] = np.nan
    return out, {
        "recovered_text_cells": len(values),
        "missing_markers": int(marker.sum() + sentinel.sum()),
    }


def recover_outcome(col: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    num = col.map(is_numeric)
    words = col[~num].astype(str).str.strip().str.lower()
    unknown = sorted(set(words) - set(OUTCOME_MAP))
    if unknown:
        raise ValueError(f"unmapped outcome text: {unknown}")
    out = pd.Series(0, index=col.index, dtype=int, name=col.name)
    out[num] = col[num].astype(int)
    out[words.index] = words.map(OUTCOME_MAP).astype(int)
    spell = col[~num].map(repr).value_counts()
    return out, {
        "recovered_text_cells": len(words),
        "missing_markers": 0,
        "spellings": {k: int(v) for k, v in sorted(spell.items())},
    }


def read_workbook() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw = pd.read_excel(
        WORKBOOK,
        sheet_name="Data",
        header=1,
        dtype=object,
        keep_default_na=False,
    )
    raw.columns = [str(c).strip() for c in raw.columns]
    absent = set(HEADERS) - set(raw.columns)
    if absent:
        raise KeyError(f"headers not found: {sorted(absent)}")
    raw = raw.rename(columns=HEADERS)[list(HEADERS.values())]
    cols, log = {}, {}
    for c in FEATURES:
        cols[c], log[c] = recover_feature(raw[c])
    cols[TARGET], log[TARGET] = recover_outcome(raw[TARGET])
    return pd.DataFrame(cols), log


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    unique = frame.drop_duplicates().reset_index(drop=True)
    left = int(unique.duplicated().sum())
    assert left == 0, "duplicates remain"
    return unique, {
        "rows_before": len(frame),
        "rows_after": len(unique),
        "removed": len(frame) - len(unique),
        "remaining": left,
    }


# ---------------------------------------------------------------------------
# 4. Pipeline
# ---------------------------------------------------------------------------
class MaskAndFlag(TransformerMixin, BaseEstimator):
    """Mask biological zeros / impossible ages and add missingness flags.

    ``fit`` records which columns contain missing values after masking
    in the rows it sees (``flag_columns_``). ``transform`` masks the same
    way and appends a 0/1 ``<col>_missing_flag`` for each of those
    columns. Nothing else is learnt, so test rows cannot leak in.
    """

    def __init__(self, zero_cols=tuple(ZERO_IS_MISSING), age=AGE_BOUNDS):
        self.zero_cols = zero_cols
        self.age = age

    def _mask(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        cols = list(self.zero_cols)
        out[cols] = out[cols].mask(out[cols].eq(0))
        out["Age"] = out["Age"].where(out["Age"].between(*self.age))
        return out

    def fit(self, X: pd.DataFrame, y=None) -> MaskAndFlag:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        masked = self._mask(X)
        self.flag_columns_ = [
            c for c in masked.columns if masked[c].isna().any()
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._mask(X)
        for c in self.flag_columns_:
            out[f"{c}_missing_flag"] = out[c].isna().astype(float)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        flags = [f"{c}_missing_flag" for c in self.flag_columns_]
        return np.asarray(list(self.feature_names_in_) + flags, dtype=object)


def model_pipeline(clf: BaseEstimator) -> Pipeline:
    return Pipeline(
        [
            ("mask_flag", MaskAndFlag()),
            ("knn", KNNImputer(n_neighbors=CFG["k"])),
            ("clf", clf),
        ]
    ).set_output(transform="pandas")


def starting_models() -> dict[str, BaseEstimator]:
    return {
        "RandomForest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "XGBoost": XGBClassifier(
            random_state=SEED, n_jobs=1, eval_metric="logloss"
        ),
    }


def cv_scheme() -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=CFG["folds"], shuffle=True, random_state=SEED
    )


def verify_knn_distances(X: pd.DataFrame) -> dict[str, Any]:
    """Compare sklearn's matmul NaN-Euclidean distances with a loop.

    Any BLAS matmul RuntimeWarnings raised by the fast path are counted
    here (recorded, not printed) before the narrow filter is installed.
    """
    A = MaskAndFlag().fit(X).transform(X).to_numpy()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fast = nan_euclidean_distances(A, A)
    n_cols = A.shape[1]
    slow = np.empty_like(fast)
    for i in range(len(A)):
        d = A - A[i]
        ok = ~np.isnan(d)
        cnt = ok.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            slow[i] = np.sqrt(
                (np.where(ok, d, 0.0) ** 2).sum(1) * n_cols / cnt
            )
    finite = np.isfinite(slow)
    diff = np.abs(fast[finite] - slow[finite])
    return {
        "rows_checked": len(A),
        "columns_in_distance": n_cols,
        "matmul_runtime_warnings_seen": sum(
            "matmul" in str(w.message) for w in seen
        ),
        "fast_finite_wherever_loop_finite": bool(
            np.isfinite(fast[finite]).all()
        ),
        "max_abs_difference": float(f"{diff.max():.3e}"),
    }


def mute_blas_matmul() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r".*encountered in matmul",
        category=RuntimeWarning,
        module=r"sklearn\.utils\.extmath",
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def measure(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    pred = pipe.predict(X)
    prob = pipe.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "precision": precision_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "accuracy": accuracy_score(y, pred),
    }
    out: dict[str, Any] = {k: r4(m[k]) for k in ORDER}
    out["confusion"] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out


def gaps(cv: dict[str, float], test: dict[str, Any]) -> dict[str, float]:
    """CV mean minus test value (positive: CV more optimistic)."""
    return {k: r4(cv[k] - test[k]) for k in CV_SCORING}


def space_text(space: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in space.items():
        key = k.removeprefix("clf__")
        if isinstance(v, list):
            out[key] = v
        else:
            out[key] = f"{v.dist.name}({', '.join(f'{a:g}' for a in v.args)})"
    return out


# ---------------------------------------------------------------------------
# 5. Training
# ---------------------------------------------------------------------------
def fit_split(part: dict[str, Any]) -> tuple[dict[str, Pipeline], dict]:
    Xtr, Xte, ytr, yte = part["Xtr"], part["Xte"], part["ytr"], part["yte"]
    best_pipes, rec = {}, {}
    for name, clf in starting_models().items():
        print(f"  [{part['label']}] {name}: default CV, randomized search")
        base = model_pipeline(clf)
        cvd = cross_validate(
            base, Xtr, ytr, cv=cv_scheme(), scoring=CV_SCORING, n_jobs=1
        )
        cv_base = {k: r4(np.mean(cvd[f"test_{k}"])) for k in CV_SCORING}
        base.fit(Xtr, ytr)
        test_base = measure(base, Xte, yte)

        rs = RandomizedSearchCV(
            model_pipeline(clone(clf)),
            SEARCH[name],
            n_iter=CFG["n_iter"],
            scoring=CV_SCORING,
            refit="recall",
            cv=cv_scheme(),
            n_jobs=1,
            random_state=SEED,
        )
        rs.fit(Xtr, ytr)
        best = rs.best_estimator_
        best_pipes[name] = best
        i = int(rs.best_index_)
        res = rs.cv_results_
        cv_best = {k: r4(res[f"mean_test_{k}"][i]) for k in CV_SCORING}
        test_best = measure(best, Xte, yte)
        rec[name] = {
            "default": {
                "cv_mean": cv_base,
                "train_refit": measure(base, Xtr, ytr),
                "test": test_base,
                "cv_minus_test": gaps(cv_base, test_base),
            },
            "tuned": {
                "best_index": i,
                "best_params": {
                    k.removeprefix("clf__"): to_json(v)
                    for k, v in sorted(rs.best_params_.items())
                },
                "flag_columns": list(
                    best.named_steps["mask_flag"].flag_columns_
                ),
                "cv_mean": cv_best,
                "cv_std": {k: r4(res[f"std_test_{k}"][i]) for k in CV_SCORING},
                "cv_per_fold": {
                    k: [
                        r4(res[f"split{f}_test_{k}"][i])
                        for f in range(CFG["folds"])
                    ]
                    for k in ("recall", "f1")
                },
                "train_refit": measure(best, Xtr, ytr),
                "test": test_best,
                "cv_minus_test": gaps(cv_best, test_best),
            },
        }
    return best_pipes, rec


# ---------------------------------------------------------------------------
# 2. Figures
# ---------------------------------------------------------------------------
SAVED: list[str] = []


def save(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGS / name,
        dpi=CFG["dpi"],
        bbox_inches="tight",
        metadata={"Software": None},
    )
    plt.close(fig)
    SAVED.append(f"figures/{name}")


def masked_copy(frame: pd.DataFrame) -> pd.DataFrame:
    view = frame.copy()
    view[ZERO_IS_MISSING] = view[ZERO_IS_MISSING].mask(
        view[ZERO_IS_MISSING].eq(0)
    )
    view["Age"] = view["Age"].where(view["Age"].between(*AGE_BOUNDS))
    return view


def eda_imbalance(data, parts) -> None:
    groups = [("All 768", data[TARGET])]
    for p in parts:
        groups += [
            (f"{p['label']}\ntrain", p["ytr"]),
            (f"{p['label']}\ntest", p["yte"]),
        ]
    x = np.arange(len(groups))
    n0 = np.array([int((g == 0).sum()) for _, g in groups])
    n1 = np.array([int((g == 1).sum()) for _, g in groups])
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    for off, n, col, lab in ((-0.2, n0, NEG, 0), (0.2, n1, POS, 1)):
        bars = ax.bar(x + off, n, 0.4, color=col, label=f"Outcome {lab}")
        ax.bar_label(bars, padding=2, fontsize=9)
    ratio = n0 / n1
    ax.set_xticks(
        x,
        [
            f"{g}\n{n1[i] / (n0[i] + n1[i]):.1%} positive\n"
            f"ratio {ratio[i]:.2f}:1"
            for i, (g, _) in enumerate(groups)
        ],
    )
    ax.set_ylim(0, n0.max() * 1.12)
    ax.set_ylabel("Patients")
    ax.set_title(
        "Class imbalance: deduplicated data and the 78/22 and 68/32 "
        "stratified splits (ratio = negatives per positive)"
    )
    ax.legend(frameon=False, loc="upper right")
    sns.despine(ax=ax)
    save(fig, "eda_1_class_imbalance.png")


def eda_violins(view) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.violinplot(
            data=view,
            x=TARGET,
            y=col,
            hue=TARGET,
            palette={0: NEG, 1: POS},
            inner="box",
            cut=0,
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Outcome")
        ax.set_title(f"{col} (observed n={int(view[col].notna().sum())})")
    fig.suptitle(
        "Violin plots by outcome (biological zeros and impossible ages "
        "hidden)",
        y=1.0,
    )
    fig.tight_layout()
    save(fig, "eda_2_violins_by_target.png")


def eda_pearson(view) -> None:
    corr = view[FEATURES + [TARGET]].corr(method="pearson")
    fl = sns.color_palette("flare", as_cmap=True)
    cmap = sns.blend_palette([fl(0.95), "white", fl(0.05)], as_cmap=True)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson correlation (pairwise observed values)")
    save(fig, "eda_3_pearson_heatmap.png")


def eda_target_corr(view) -> dict[str, float]:
    r = view[FEATURES].corrwith(view[TARGET]).sort_values()
    colours = sns.color_palette("flare", len(r))
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.barh(r.index, r.values, color=colours)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in r.values], padding=3)
    ax.set_xlim(0, r.max() * 1.15)
    ax.set_xlabel("Pearson r with Outcome (pairwise observed values)")
    ax.set_title("Features ranked by correlation with Outcome")
    sns.despine(ax=ax)
    save(fig, "eda_4_target_correlation_ranking.png")
    return {k: r4(v) for k, v in r.sort_values(ascending=False).items()}


def plot_confusions(parts, tuned, records) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    cmap = sns.color_palette("flare", as_cmap=True)
    for r, p in enumerate(parts):
        for c, name in enumerate(("RandomForest", "XGBoost")):
            cm = confusion_matrix(
                p["yte"],
                tuned[p["label"]][name].predict(p["Xte"]),
                labels=[0, 1],
            )
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=cmap,
                cbar=False,
                square=True,
                annot_kws={"size": 14},
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=axes[r, c],
            )
            t = records[p["label"]]["models"][name]["tuned"]["test"]
            axes[r, c].set_title(
                f"{p['label']} tuned {name}\n"
                f"Recall {t['recall']:.3f} | F1 {t['f1']:.3f}"
            )
    fig.tight_layout()
    save(fig, "confusion_tuned_paired.png")


def plot_convergence(parts, tuned) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, len(parts), figsize=(14, 9.5))
    for col, p in enumerate(parts):
        Xa, Xb, ya, yb = train_test_split(
            p["Xtr"],
            p["ytr"],
            test_size=CFG["inner_share"],
            stratify=p["ytr"],
            random_state=SEED,
        )
        xgb = tuned[p["label"]]["XGBoost"]
        prep = clone(xgb[:-1]).fit(Xa, ya)
        A, B = prep.transform(Xa), prep.transform(Xb)
        prm = {**xgb.named_steps["clf"].get_params(), "n_estimators": 600}
        booster = XGBClassifier(**prm).fit(
            A, ya, eval_set=[(A, ya), (B, yb)], verbose=False
        )
        h = booster.evals_result()
        tr, va = h["validation_0"]["logloss"], h["validation_1"]["logloss"]
        low = int(np.argmin(va)) + 1
        n_xgb = int(xgb.named_steps["clf"].n_estimators)
        ax = axes[0, col]
        it = np.arange(1, len(tr) + 1)
        ax.plot(it, tr, color=POS, lw=2, label="Train")
        ax.plot(it, va, color=NEG, lw=2, label="Inner validation")
        ax.axvline(
            low,
            color=FLARE[3],
            ls="--",
            lw=1.2,
            label=f"Lowest validation ({low})",
        )
        ax.axvline(
            n_xgb,
            color="grey",
            ls=":",
            lw=1.5,
            label=f"Tuned rounds ({n_xgb})",
        )
        ax.set_title(f"{p['label']}: XGBoost log-loss by round")
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("Log-loss")
        ax.legend(
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=9,
        )

        rf = tuned[p["label"]]["RandomForest"]
        prep = clone(rf[:-1]).fit(Xa, ya)
        A, B = prep.transform(Xa), prep.transform(Xb)
        rp = rf.named_steps["clf"].get_params()
        trees, tr_rec, va_rec, va_f1, oob_rec = [], [], [], [], []
        for n in range(25, 601, 25):
            forest = RandomForestClassifier(
                **{**rp, "n_estimators": n, "oob_score": True}
            ).fit(A, ya)
            oob_pred = forest.oob_decision_function_.argmax(axis=1)
            trees.append(n)
            tr_rec.append(r4(recall_score(ya, forest.predict(A))))
            va_rec.append(r4(recall_score(yb, forest.predict(B))))
            va_f1.append(r4(f1_score(yb, forest.predict(B))))
            oob_rec.append(r4(recall_score(ya, oob_pred)))
        ax = axes[1, col]
        ax.plot(trees, tr_rec, "o-", ms=3, color=POS, label="Train recall")
        ax.plot(
            trees, va_rec, "s-", ms=3, color=NEG, label="Validation recall"
        )
        ax.plot(
            trees, oob_rec, "^--", ms=3, color=FLARE[3], label="OOB recall"
        )
        ax.plot(
            trees, va_f1, "d:", ms=3, color=FLARE[5], label="Validation F1"
        )
        n_rf = int(rp["n_estimators"])
        ax.axvline(
            n_rf, color="grey", ls=":", lw=1.5, label=f"Tuned trees ({n_rf})"
        )
        ax.set_title(f"{p['label']}: Random Forest vs number of trees")
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Score")
        ax.legend(
            frameon=False,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=9,
        )
        out[p["label"]] = {
            "inner_holdout_rows": {"fit": len(ya), "validation": len(yb)},
            "xgboost": {
                "lowest_validation_round": low,
                "lowest_validation_logloss": r4(min(va)),
                "tuned_rounds": n_xgb,
                "train_logloss_at_tuned": r4(tr[n_xgb - 1]),
                "validation_logloss_at_tuned": r4(va[n_xgb - 1]),
            },
            "random_forest": {
                "trees": trees,
                "train_recall": tr_rec,
                "validation_recall": va_rec,
                "oob_recall": oob_rec,
                "validation_f1": va_f1,
                "tuned_trees": n_rf,
            },
        }
    fig.tight_layout(h_pad=3.0)
    save(fig, "convergence_train_validation.png")
    return out


def plot_importance(p, models) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for r, name in enumerate(("RandomForest", "XGBoost")):
        pipe = models[name]
        clf = pipe.named_steps["clf"]
        builtin = pd.Series(
            clf.feature_importances_, index=clf.feature_names_in_
        )
        perm = permutation_importance(
            pipe,
            p["Xte"],
            p["yte"],
            scoring="f1",
            n_repeats=CFG["perm_repeats"],
            random_state=SEED,
            n_jobs=1,
        )
        pm = pd.Series(perm.importances_mean, index=FEATURES)
        ps = pd.Series(perm.importances_std, index=FEATURES)
        b = builtin.sort_values()
        o = pm.sort_values().index
        axes[r, 0].barh(b.index, b.values, color=FLARE[2])
        axes[r, 0].set_title(f"{name}: built-in importance (with flags)")
        axes[r, 1].barh(o, pm[o], xerr=ps[o], color=FLARE[5], ecolor="grey")
        axes[r, 1].axvline(0, color="black", lw=0.8)
        axes[r, 1].set_title(f"{name}: test permutation (F1 drop)")
        out[name] = {
            "builtin": {k: r4(v) for k, v in builtin.items()},
            "permutation_f1_mean": {k: r4(v) for k, v in pm.items()},
            "permutation_f1_std": {k: r4(v) for k, v in ps.items()},
        }
    fig.suptitle(f"Feature importance, tuned models, {p['label']}", y=1.0)
    fig.tight_layout()
    save(fig, f"feature_importance_{p['label'].replace('/', '_')}.png")
    return out


def confusion_cell_profile(p, pipe: Pipeline) -> dict[str, Any]:
    """Masked (not imputed) test values averaged per confusion cell."""
    masked = pipe.named_steps["mask_flag"]._mask(p["Xte"])
    pred = pipe.predict(p["Xte"])
    truth = p["yte"].to_numpy()
    cells = {
        "TN": (truth == 0) & (pred == 0),
        "FP": (truth == 0) & (pred == 1),
        "FN": (truth == 1) & (pred == 0),
        "TP": (truth == 1) & (pred == 1),
    }
    out = {}
    for cell, sel in cells.items():
        part = masked[sel]
        out[cell] = {
            "patients": int(sel.sum()),
            "features": {
                f: {
                    "observed_n": int(part[f].notna().sum()),
                    "mean": (
                        round(float(part[f].mean()), 3)
                        if part[f].notna().any()
                        else None
                    ),
                }
                for f in FEATURES
            },
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    sns.set_theme(style="whitegrid", palette=CFG["palette"])
    parsed, log = read_workbook()
    data, dedup = deduplicate(parsed)
    feat = sum(log[c]["recovered_text_cells"] for c in FEATURES)
    tgt = log[TARGET]["recovered_text_cells"]
    markers = sum(v["missing_markers"] for v in log.values())
    for c, lg in log.items():
        print(
            f"{c:<26} recovered={lg['recovered_text_cells']:>4} "
            f"missing_markers={lg['missing_markers']:>3}"
        )
    print(
        f"Recovered {feat + tgt} cells ({feat} + {tgt}, "
        f"{len(log[TARGET]['spellings'])} spellings); {markers} missing "
        f"markers; rows {dedup['rows_before']} -> {dedup['rows_after']}"
    )
    assert feat + tgt == 722 and markers == 157
    assert dedup["rows_after"] == 768 and dedup["remaining"] == 0

    parts = []
    for label, share in CFG["splits"]:
        Xtr, Xte, ytr, yte = train_test_split(
            data[FEATURES],
            data[TARGET],
            test_size=share,
            stratify=data[TARGET],
            random_state=SEED,
        )
        assert len(yte) == math.ceil(share * len(data))
        parts.append(
            {"label": label, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}
        )

    view = masked_copy(data)
    eda_imbalance(data, parts)
    eda_violins(view)
    eda_pearson(view)
    target_r = eda_target_corr(view)

    knn_check = verify_knn_distances(parts[0]["Xtr"])
    print(
        f"KNN distance check: {knn_check['matmul_runtime_warnings_seen']} "
        "matmul warnings, max |fast - loop| = "
        f"{knn_check['max_abs_difference']}"
    )
    assert knn_check["fast_finite_wherever_loop_finite"]
    assert knn_check["max_abs_difference"] < 1e-8
    mute_blas_matmul()

    records: dict[str, Any] = {}
    tuned: dict[str, dict[str, Pipeline]] = {}
    for p in parts:
        print(
            f"\nSplit {p['label']}: {len(p['ytr'])} train / "
            f"{len(p['yte'])} test"
        )
        tuned[p["label"]], models = fit_split(p)
        records[p["label"]] = {
            "n_train": len(p["ytr"]),
            "n_test": len(p["yte"]),
            "train_classes": tally(p["ytr"]),
            "test_classes": tally(p["yte"]),
            "test_index_overlap_with_train": len(
                set(p["Xtr"].index) & set(p["Xte"].index)
            ),
            "models": models,
        }

    plot_confusions(parts, tuned, records)
    curves = plot_convergence(parts, tuned)
    diagnostics = {
        p["label"]: {
            "feature_importance": plot_importance(p, tuned[p["label"]]),
            "error_profile": {
                n: confusion_cell_profile(p, m)
                for n, m in tuned[p["label"]].items()
            },
            "convergence": curves[p["label"]],
        }
        for p in parts
    }

    lead = ORDER[:6]
    print(
        f"\n{'split':<6} {'model':<13} {'stage':<8}"
        + "".join(f"{c:>10}" for c in lead)
    )
    for label, rec in records.items():
        for name, st in rec["models"].items():
            for stage in ("default", "tuned"):
                t = st[stage]["test"]
                print(
                    f"{label:<6} {name:<13} {stage:<8}"
                    + "".join(f"{t[c]:>10.3f}" for c in lead)
                )

    ages = data["Age"].dropna()
    summary = {
        "settings": {
            "seed": SEED,
            "splits": dict(CFG["splits"]),
            "cv": (
                "StratifiedKFold(n_splits=5, shuffle=True, random_state=123)"
            ),
            "search": (
                "RandomizedSearchCV(n_iter=25, scoring='recall', n_jobs=1, "
                "random_state=123)"
            ),
            "pipeline": [
                (
                    "MaskAndFlag (Glucose/BloodPressure/SkinThickness/"
                    "Insulin/BMI zeros and Age outside 18-100 -> NaN, plus "
                    "<col>_missing_flag for columns with missing values in "
                    "the fitted rows)"
                ),
                "KNNImputer(n_neighbors=9)",
                "RandomForestClassifier | XGBClassifier",
            ],
            "knn_scale_note": (
                "KNNImputer works on the raw clinical scales (no scaling "
                "step), so wide-range columns such as Insulin and Glucose "
                "dominate the NaN-Euclidean neighbour distance. The 0/1 "
                "missing flags are also part of that distance."
            ),
            "knn_distance_check": {
                **knn_check,
                "note": (
                    "Spurious macOS Accelerate BLAS matmul RuntimeWarnings "
                    "from sklearn.utils.extmath are muted only after this "
                    "loop comparison passes."
                ),
            },
            "search_space": {m: space_text(s) for m, s in SEARCH.items()},
            "palette": CFG["palette"],
            "dpi": CFG["dpi"],
        },
        "data": {
            "source": WORKBOOK.name,
            "per_column": log,
            "recovered_feature_cells": feat,
            "recovered_target_cells": tgt,
            "recovered_total_cells": feat + tgt,
            "missing_markers_total": markers,
            "target_spellings": len(log[TARGET]["spellings"]),
            "deduplication": dedup,
            "class_counts": tally(data[TARGET]),
            "positive_rate": r4(data[TARGET].mean()),
            "biological_zeros_768": {
                c: int(data[c].eq(0).sum()) for c in ZERO_IS_MISSING
            },
            "impossible_ages": sorted(
                float(a) for a in ages[~ages.between(*AGE_BOUNDS)]
            ),
            "missing_after_masking_768": {
                c: int(view[c].isna().sum()) for c in FEATURES
            },
            "pearson_r_with_outcome": target_r,
        },
        "splits": records,
        "diagnostics": diagnostics,
        "figures": SAVED,
    }
    OUT.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(SAVED)} figures and {OUT.name}")


if __name__ == "__main__":
    main()
