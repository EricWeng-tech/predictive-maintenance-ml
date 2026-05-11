# Predictive Maintenance Failure Prediction

This project builds machine-learning models to predict device failure from daily telemetry readings. The dataset is highly imbalanced: only 106 of 124,494 records are failures, so the modeling goal is not just high accuracy, but identifying rare failure events with useful recall.

## Project Highlights

- Task: binary classification for device failure prediction
- Dataset: 124,494 daily telemetry records from 1,169 devices
- Target: `failure` (`0 = normal`, `1 = failed`)
- Features: `metric1` through `metric9`
- Challenge: severe class imbalance, with a failure rate of about 0.085%
- Models: Random Forest and XGBoost
- Evaluation: Accuracy, Precision, Recall, F1-score, ROC-AUC
- Model-selection emphasis: Recall, because missed failures are costly in maintenance planning

## Results

The original notebook compares Random Forest and XGBoost under class imbalance. XGBoost achieved stronger recall and ROC-AUC in the saved comparison, while Random Forest produced high apparent accuracy but struggled to identify the rare failure class.

![Model comparison](results/model_comparison.png)

## Exploratory Analysis

The failure class is extremely rare, which makes plain accuracy misleading.

![Failure distribution](results/failure_distribution.png)

Feature correlation and failure-group comparisons show that several telemetry metrics contain signal, while some metrics are strongly correlated.

![Correlation heatmap](results/correlation_heatmap.png)

![Features by failure](results/feature_by_failure.png)

## Feature Importance

Both tree-based models provide feature importance estimates, which help identify telemetry signals associated with failures.

![Random Forest feature importance](results/rf_feature_importance.png)

![XGBoost feature importance](results/xgb_feature_importance.png)

## Repository Structure

```text
.
├── data/
│   └── README.md
├── notebooks/
│   └── maintenance_analysis.ipynb
├── results/
│   ├── correlation_heatmap.png
│   ├── failure_distribution.png
│   ├── feature_by_failure.png
│   ├── model_comparison.png
│   ├── rf_feature_importance.png
│   ├── rf_n_estimators.png
│   └── xgb_feature_importance.png
├── src/
│   └── train_models.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset at:

```text
data/maintenance_prediction.csv
```

Run the training script:

```bash
python src/train_models.py --data data/maintenance_prediction.csv --output-dir outputs
```

If `xgboost` is not installed, the script still runs the Random Forest baseline and skips the XGBoost model.

## Skills Demonstrated

- Imbalanced binary classification
- Predictive maintenance modeling
- Random Forest and XGBoost training
- Recall-oriented model selection
- Feature importance analysis
- Telemetry data cleaning and visualization

## Data Source Note

The course folder included a local copy of the telemetry dataset. Since the redistribution license was not included, the raw CSV is intentionally excluded from this repository. See [data/README.md](data/README.md) for the expected schema and reference links.
