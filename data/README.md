# Data

This project uses a public predictive-maintenance device telemetry dataset commonly distributed as `device_failure.csv` or `maintenance_prediction.csv`.

The local course copy contained:

| Property | Value |
|---|---:|
| Rows | 124,494 |
| Columns | 12 |
| Unique devices | 1,169 |
| Failure records | 106 |
| Failure rate | 0.085% |

Expected columns:

```text
date, device, failure, metric1, metric2, metric3, metric4, metric5, metric6, metric7, metric8, metric9
```

Because the original redistribution license is not included in the course folder, the CSV is not committed to this repository. To reproduce the analysis, place the dataset here:

```text
data/maintenance_prediction.csv
```

Reference examples of the same public dataset:

- https://chriskoniniec.github.io/archivers/predictive_maintenance
- https://amirhessam88.github.io/imbalanced-classification/

