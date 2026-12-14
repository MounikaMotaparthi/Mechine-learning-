# Diabetes detection with recall and F1: Random Forest vs XGBoost

Random Forest and XGBoost on the assignment spreadsheet, tuned to find
as many diabetic patients as possible. The headline metrics are
**recall** and **F1**. PR-AUC, ROC-AUC, precision, F2, balanced
accuracy, MCC, accuracy and TN/FP/FN/TP counts are also reported.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx`. A run
takes about 85 seconds on a laptop CPU and writes `results_summary.json`
plus 8 PNG figures (300 DPI, `flare`) to `figures/`. Two consecutive
runs gave byte-identical files and printed no warnings.

## Steps

1. **Recovery.** The blank first row is skipped and headers are
   stripped. 722 text cells are converted: 396 feature cells (quotes,
   units, comma decimals, "zero") and 326 outcome cells in 10 spellings,
   mapped to 0/1. 157 missing markers become NaN. Unknown text stops the
   run.
2. **Deduplication.** 8 exact duplicates are dropped (776 to 768, 500
   negative and 268 positive) before splitting, and the script asserts
   none remain.
3. **EDA.** The charts come from a masked descriptive copy (biological
   zeros and the ages -25 and 500 hidden) that never reaches a model.
4. **Splits.** Stratified 78/22 (599/169) and 68/32 (522/246),
   `random_state=123`. No test row is also in training.
5. **Pipeline.** Each step is fitted on training rows or CV training
   folds only:
   - `MaskAndFlag`:
     - zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI,
       and ages outside 18 to 100, become NaN;
     - `fit` records which columns have missing values in the rows it
       sees;
     - `transform` adds a 0/1 `<col>_missing_flag` for each of those
       columns.

     In every tuned model the flagged columns are Pregnancies, Glucose,
     BloodPressure, SkinThickness, Insulin, BMI and Age. DPF has no
     missing values.
   - `KNNImputer(n_neighbors=9)`.
   - `RandomForestClassifier` or `XGBClassifier`.

   The 8 clinical names and the flag names are kept through the
   pipeline.
6. **Tuning.** `RandomizedSearchCV(n_iter=25, scoring={...}, refit="recall",
   n_jobs=1, random_state=123)` over `StratifiedKFold(n_splits=5,
   shuffle=True, random_state=123)`. F1, PR-AUC, ROC-AUC and precision
   are also scored alongside recall in CV. The JSON records:
   - the winning candidate's `best_index_`;
   - its 5-fold means, standard deviations and per-fold recall and F1;
   - refit training scores and CV-minus-test gaps.
7. **Diagnostics.**
   - Paired confusion matrices.
   - Train and inner-validation curves on a stratified hold-out from the
     training rows: XGBoost log-loss by round, and Random Forest train,
     validation and out-of-bag recall plus validation F1 by tree count.
   - Built-in importance over the clinical and flag columns, and test
     permutation importance over the 8 input features (F1 drop).
   - TN/FP/FN/TP means of masked, not imputed, test values, each with
     its non-NaN denominator.

## Search distributions

| Model | Distributions |
|---|---|
| Random Forest | `n_estimators` randint(150, 601), `max_depth` {3, 4, 6, 8, 12, None}, `min_samples_leaf` randint(1, 12), `max_features` {sqrt, 0.4, 0.7}, `class_weight` {balanced, balanced_subsample, None}, `criterion` {gini, entropy} |
| XGBoost | `n_estimators` randint(100, 501), `max_depth` randint(2, 7), `learning_rate` loguniform(0.01, 0.25), `subsample` uniform(0.6, 1.0), `colsample_bytree` uniform(0.5, 1.0), `min_child_weight` randint(1, 10), `gamma` uniform(0, 1.5), `scale_pos_weight` uniform(1, 3.5) |

## Figures

| File | Content |
|---|---|
| `eda_1_class_imbalance.png` | Class counts, positive share and imbalance ratio for the 768 rows and each partition |
| `eda_2_violins_by_target.png` | Violin plots of all 8 features by outcome |
| `eda_3_pearson_heatmap.png` | Pearson correlation |
| `eda_4_target_correlation_ranking.png` | Features ranked by Pearson r with Outcome |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost, both splits |
| `convergence_train_validation.png` | XGBoost log-loss and RF score curves |
| `feature_importance_78_22.png`, `feature_importance_68_32.png` | Built-in and permutation importance |

## Notes on KNN imputation

- **Raw scales.** `KNNImputer` works on the raw clinical scales, with no
  scaling step. Wide-range columns such as Insulin and Glucose therefore
  dominate the neighbour distance. The 0/1 flags are also part of that
  distance, but they count for little next to those ranges.
- **BLAS warnings.** On macOS Accelerate BLAS, the matrix maths behind
  KNN's distances can raise spurious divide, overflow or invalid
  `RuntimeWarning`s. Before muting them, the script compares sklearn's
  distances with a brute-force loop over the first training set.
  - That check saw 3 such warnings.
  - The largest difference was 1.4e-11, and every finite distance
    matched.

  Only then does the script mute that one message, and only from
  `sklearn.utils.extmath`. The check result is stored under
  `settings.knn_distance_check`.
