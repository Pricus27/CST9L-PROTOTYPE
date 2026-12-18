# Data

The Cell2Cell files are not stored in this repository. Download them from Kaggle:

**Dataset:** [Telecom churn (Cell2Cell)](https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom)

Put these two files in this folder:

| File | Rows | Use |
|---|---|---|
| `cell2celltrain.csv` | 51,047 labeled (14,711 churners, 28.82%) | Training and cross-validated evaluation |
| `cell2cellholdout.csv` | 20,000, `Churn` is blank (`NA`) | Scored by `score_holdout.py` only, no accuracy can be measured |

The scripts also look in `~/Downloads/`, or you can set `DATA_PATH` and `HOLDOUT_PATH`.
