# Precision-recall graphs

- `outputs/wildfire_model_pr_curves.png` and `.pdf`: full curves from models rebuilt with saved settings.
- `outputs/wildfire_model_pr_curves_detail.png`: the same curves with the precision axis limited to 0-0.12.
- `outputs/wildfire_model_auprc.png` and `.pdf`: average precision scores from the latest matching test logs for each model and feature set.
- `outputs/wildfire_model_auprc.csv`: saved scores, rebuilt scores, differences, and source log names.
- `outputs/wildfire_model_pr_curve_points.csv`: calculated precision and recall values for each curve.

Optimized logistic regression has no saved log. It is marked as not available.
The landscape-only optimized XGBoost model uses settings tuned for the combined feature set; it was not tuned separately.

The logs call average precision `pr_auc`. These graphs use that definition of AUPRC. They do not use trapezoidal integration.

The logs do not contain full curve points. The script rebuilds predictions with
the shared cleaning, preprocessing, and time split in `models/common.py`. It uses a 10% sample,
stratified by target within each month. Test months are August to December 2024.

Curve legends show rebuilt average precision; bars show saved scores. The CSV
records differences between them. The curves use new predictions, not archived
predictions from the logged runs.

Run `python models/generate_pr_curves.py` in an environment with the dependencies used by `models/generate_roc_curves.py`.
