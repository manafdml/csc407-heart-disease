# Heart Disease Screening with Machine Learning

**CSC 407 – AI Essentials · Term paper · Group 13**
Mahamood Manaf (UG0845023) · Yakubu Hamad Sulemana (UG0814023)

This project compares three classification models (**Logistic Regression**, a **Decision Tree** and a **Random Forest**) for identifying patients with heart disease, using the UCI Heart Disease dataset (Cleveland subset, 303 patients). Recall is the main metric, because in screening a missed sick patient is far worse than a false alarm.

## Main results (test set, 61 patients, threshold 0.5)

| Model | Precision | Recall | F1-score | ROC-AUC | Missed (of 28) |
|---|---|---|---|---|---|
| Random Forest | 0.839 | 0.929 | 0.881 | 0.953 | 2 |
| Logistic Regression | 0.812 | 0.929 | 0.867 | 0.958 | 2 |
| Decision Tree | 0.690 | 0.714 | 0.702 | 0.845 | 8 |

At a screening threshold of 0.30 (chosen on training data only), Random Forest missed **0** of the 28 sick test patients.

## Files

| File | Contents |
|---|---|
| `Heart_Disease_Model_Comparison.ipynb` | Full notebook, already run, with all outputs and charts |
| `heart_disease_models.py` | The same analysis as a plain Python script |
| `data/processed.cleveland.data` | The Cleveland dataset (identical to the UCI file) |
| `figures/` | All eight charts (class balance, distributions, confusion matrices, ROC, metrics, CV spread, threshold, feature importance) |
| `model_comparison_test.csv` | Test-set metrics |
| `model_comparison_cv.csv` | Repeated 5-fold cross-validation (25 rounds) |
| `threshold_comparison_test.csv` | Default vs screening threshold |
| `requirements.txt` | Python packages needed |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Heart_Disease_Model_Comparison.ipynb   # then Run All
# or, without Jupyter:
python heart_disease_models.py
```

It also runs in Google Colab: upload the notebook and the `data` folder (if the data folder is missing, the code downloads the file from UCI). The run takes under a minute. The random seed is fixed at 42, so the numbers are identical every time.

## Data source

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
