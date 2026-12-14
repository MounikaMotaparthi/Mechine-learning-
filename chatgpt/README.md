# Diabetes classification · ChatGPT lane

This experiment compares Random Forest and XGBoost at their default and recall-tuned settings. Each configuration is evaluated on two independently stratified holdouts from the same 768 deduplicated records.

## Reproduce

From this directory, with Python 3.12:

```sh
python3.12 -m pip install -r requirements.txt
python3.12 main.py
```

The workbook must be at `../data/MLNN_assignment_data_2026A.xlsx`. The script reads its `Data` sheet, logs each column’s recovered text and missing-marker counts, and rewrites the results and figures. The workbook is not modified.

## Experimental design

- The parser recognizes only the workbook’s known numeric formats, units and outcome spellings. After normalization, eight exact duplicate records are removed before splitting. Outcome 1 is the positive class.
- The 78/22 split has 599 training and 169 test records. The 68/32 split has 522 training and 246 test records. Both use stratification and seed 123. Their holdouts may overlap and are not independent replications.
- Each pipeline masks biological zeros and out-of-range ages, learns which clinical variables need a missingness flag, then fits a nine-neighbor KNN imputer. All fitting happens inside the training partition or the training part of a CV fold. Flags are included in the imputer’s distance alongside the unscaled clinical features.
- For each split and model, 25 randomized candidates are ranked by mean recall over five shuffled stratified folds. The winning candidate’s training and validation recall come directly from its search index. Other CV metrics are computed by repeating the same folds with exactly that candidate’s parameters. The winning pipeline is refitted on the full training partition.
- Precision–recall area is reported as average precision. Threshold-based metrics use each estimator’s default predictions. CV-to-test gaps are mean validation score minus test score. The convergence chart varies tree count with other tuned parameters fixed and plots both training and validation recall across the same five training folds. It is descriptive, not a second tuning stage.
- EDA and the error profiles use a separate masked, unimputed copy. Error profiles show the mean and observed nonmissing count of each clinical variable within each confusion cell. Missingness flag importance is displayed separately by name. Native importances are model-specific and are not causal estimates.

## Outputs

`results_summary.json` stores the audit, splits, CV folds, held-out scores, refit scores, confusion counts, importances and observed-value error profiles. `figures/` contains four EDA charts, one four-panel confusion figure, one four-panel convergence figure and a feature-importance figure for each split. All eight figures are rendered at 300 DPI.
