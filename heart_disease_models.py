"""Heart disease screening: Logistic Regression vs Decision Tree vs Random Forest.

CSC 407 AI Essentials, Group 13. Plain-script version of Heart_Disease_Model_Comparison.ipynb.
Run:  python heart_disease_models.py   (charts go to figures/, tables to *.csv)
"""

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows

try:
    display  # defined inside Jupyter
except NameError:
    def display(obj):
        print(obj.to_string() if hasattr(obj, "to_string") else obj)


# ======================================================================
# Comparing Machine Learning Models for Heart Disease Screening
# ======================================================================

# ======================================================================
# 1. Setup
# ======================================================================
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RepeatedStratifiedKFold, GridSearchCV,
                                     cross_validate, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             accuracy_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42                      # one seed used everywhere
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)

# Consistent colours for the three models (used in every chart)
MODEL_COLORS = {"Logistic Regression": "#257de0",
                "Decision Tree": "#f47230",
                "Random Forest": "#00b894"}
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e6e6e6", "axes.edgecolor": "#999999",
                     "figure.dpi": 110})
print("Libraries loaded. Random seed =", RANDOM_STATE)

# ======================================================================
# 2. Load and inspect the data
# ======================================================================
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
LOCAL_PATH = Path("data/processed.cleveland.data")
UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")

source = LOCAL_PATH if LOCAL_PATH.exists() else UCI_URL
df = pd.read_csv(source, header=None, names=COLUMNS, na_values="?")
print(f"Loaded from: {source}")
print(f"Shape: {df.shape[0]} patients x {df.shape[1]} columns")
display(df.head())
print("Data types and non-missing counts:")
df.info()
print("\nMissing values per column:")
missing = df.isna().sum()
print(missing[missing > 0])
print(f"\nRows with at least one missing value: {df.isna().any(axis=1).sum()} of {len(df)}")
display(df.describe().T.round(2))

# ======================================================================
# 3. Define the target and the feature types
# ======================================================================
df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns="num")

counts = df["target"].value_counts().sort_index()
print("Class balance:")
for label, n in counts.items():
    name = "No disease (0)" if label == 0 else "Disease (1)"
    print(f"  {name:<16} {n:>4}  ({n / len(df):.1%})")

fig, ax = plt.subplots(figsize=(5, 3.2))
bars = ax.bar(["No disease", "Disease"], counts.values,
              color=["#9c9c9c", "#257de0"], width=0.55)
ax.bar_label(bars, labels=[f"{n} ({n/len(df):.0%})" for n in counts.values], padding=3)
ax.set_ylabel("Number of patients")
ax.set_title("Class balance in the Cleveland dataset")
ax.set_ylim(0, counts.max() * 1.18)
ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "01_class_balance.png", dpi=200); plt.show()
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
BINARY = ["sex", "fbs", "exang"]

X = df[NUMERIC + CATEGORICAL + BINARY]
y = df["target"]
print(f"{len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical + {len(BINARY)} binary = {X.shape[1]} features")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
palette = {0: "#9c9c9c", 1: "#257de0"}
for ax, col, title in zip(axes, ["age", "thalach", "oldpeak"],
                          ["Age (years)", "Max heart rate (thalach)", "ST depression (oldpeak)"]):
    sns.kdeplot(data=df, x=col, hue="target", fill=True, common_norm=False,
                palette=palette, alpha=0.35, linewidth=2, ax=ax, legend=False)
    ax.set_title(title); ax.set_xlabel(""); ax.set_yticks([])
    ax.set_ylabel("")
axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9c9c9c", alpha=.6),
                        plt.Rectangle((0, 0), 1, 1, color="#257de0", alpha=.6)],
               labels=["No disease", "Disease"], frameon=False, loc="upper left")
fig.suptitle("Distribution of selected features by diagnosis", y=1.02)
plt.tight_layout(); plt.savefig(FIG_DIR / "02_feature_distributions.png", dpi=200, bbox_inches="tight"); plt.show()

# ======================================================================
# 4. Train/test split — done *before* any preprocessing
# ======================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

print(f"Training set: {X_train.shape[0]} patients  (disease rate {y_train.mean():.1%})")
print(f"Test set:     {X_test.shape[0]} patients  (disease rate {y_test.mean():.1%})")
print(f"Missing values in training set: {X_train.isna().sum().sum()}, in test set: {X_test.isna().sum().sum()}")

# ======================================================================
# 5. Preprocessing pipelines
# ======================================================================
def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build the preprocessing step. Scaling is optional (only needed for Logistic Regression)."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    binary_steps = [("impute", SimpleImputer(strategy="most_frequent"))]

    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC),
        ("cat", Pipeline(categorical_steps), CATEGORICAL),
        ("bin", Pipeline(binary_steps), BINARY),
    ])

pipelines = {
    "Logistic Regression": Pipeline([
        ("prep", make_preprocessor(scale_numeric=True)),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
    "Decision Tree": Pipeline([
        ("prep", make_preprocessor(scale_numeric=False)),
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
    "Random Forest": Pipeline([
        ("prep", make_preprocessor(scale_numeric=False)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
}

# Show what the preprocessing produces (fit on training data only)
prep_demo = make_preprocessor(scale_numeric=True).fit(X_train)
feature_names = prep_demo.get_feature_names_out()
print(f"After one-hot encoding, the {X.shape[1]} original features become {len(feature_names)} model inputs:")
print([n.split("__")[1] for n in feature_names])

# ======================================================================
# 6. Train and tune the three models
# ======================================================================
param_grids = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [2, 3, 4, 5, 6, None],
                      "model__min_samples_leaf": [1, 5, 10, 20]},
    "Random Forest": {"model__n_estimators": [300],
                      "model__max_depth": [3, 5, None],
                      "model__min_samples_leaf": [1, 3, 5],
                      "model__max_features": ["sqrt", 0.5]},
}

inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
best_models, tuning_rows = {}, []

for name, pipe in pipelines.items():
    search = GridSearchCV(pipe, param_grids[name], scoring="roc_auc",
                          cv=inner_cv, n_jobs=-1)
    search.fit(X_train, y_train)
    best_models[name] = search.best_estimator_
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    tuning_rows.append({"Model": name, "Best settings": params,
                        "CV ROC-AUC (train)": round(search.best_score_, 3)})

display(pd.DataFrame(tuning_rows).set_index("Model"))

# ======================================================================
# 7. Evaluate on the test set
# ======================================================================
def evaluate(model, X_, y_, threshold=0.5):
    """Return a dict of metrics plus predictions for one fitted model."""
    proba = model.predict_proba(X_)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_, pred).ravel()
    return {"Precision": precision_score(y_, pred),
            "Recall": recall_score(y_, pred),
            "F1-score": f1_score(y_, pred),
            "ROC-AUC": roc_auc_score(y_, proba),
            "Accuracy": accuracy_score(y_, pred),
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "_proba": proba, "_pred": pred}

results = {name: evaluate(m, X_test, y_test) for name, m in best_models.items()}

comparison = pd.DataFrame({name: {k: v for k, v in r.items() if not k.startswith("_")}
                           for name, r in results.items()}).T
comparison = comparison.rename(columns={"FN": "Missed patients (FN)", "FP": "False alarms (FP)"})
metric_cols = ["Precision", "Recall", "F1-score", "ROC-AUC", "Accuracy"]
comparison[metric_cols] = comparison[metric_cols].astype(float).round(3)
count_cols = ["TP", "Missed patients (FN)", "False alarms (FP)", "TN"]
comparison[count_cols] = comparison[count_cols].astype(int)
comparison.to_csv("model_comparison_test.csv")

print("Side-by-side comparison on the test set (61 patients, 28 with disease):")
display(comparison)
for name, r in results.items():
    print(f"=== {name} ===")
    print(classification_report(y_test, r["_pred"], target_names=["No disease", "Disease"], digits=3))

# ======================================================================
# Confusion matrices
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
labels = ["No disease", "Disease"]
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["_pred"])
    annot = np.array([[f"{cm[0,0]}\nTrue negative", f"{cm[0,1]}\nFalse alarm"],
                      [f"{cm[1,0]}\nMissed (FN)", f"{cm[1,1]}\nTrue positive"]])
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=labels, yticklabels=labels, vmin=0, vmax=cm.max(),
                linewidths=2, linecolor="white", annot_kws={"fontsize": 11})
    ax.set_title(f"{name}\nRecall {r['Recall']:.2f} · Precision {r['Precision']:.2f}",
                 fontsize=11)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual" if ax is axes[0] else "")
fig.suptitle("Confusion matrices on the test set (threshold 0.5)", y=0.99, fontsize=13)
plt.tight_layout(); plt.savefig(FIG_DIR / "03_confusion_matrices.png", dpi=200, bbox_inches="tight"); plt.show()

# ======================================================================
# ROC curves
# ======================================================================
fig, ax = plt.subplots(figsize=(6, 5.2))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["_proba"])
    ax.plot(fpr, tpr, lw=2, color=MODEL_COLORS[name], label=f"{name} (AUC = {r['ROC-AUC']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color="#9c9c9c", label="Random guess (AUC = 0.5)")
ax.set_xlabel("False positive rate (healthy patients wrongly flagged)")
ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves on the test set")
ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
ax.legend(loc="lower right", frameon=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "04_roc_curves.png", dpi=200); plt.show()
# A compact bar chart of the main metrics, handy for a presentation slide
plot_df = comparison[["Precision", "Recall", "F1-score", "ROC-AUC"]].reset_index(names="Model") \
    .melt(id_vars="Model", var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette=MODEL_COLORS,
            ax=ax, width=0.75, edgecolor="white", linewidth=2, saturation=1)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)
ax.set_ylim(0, 1.08); ax.set_xlabel(""); ax.set_ylabel("Score (test set)")
ax.set_title("Model comparison on the test set")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "05_metric_comparison.png", dpi=200, bbox_inches="tight"); plt.show()

# ======================================================================
# 8. Cross-validation: how stable are these results?
# ======================================================================
outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
scoring = {"Precision": "precision", "Recall": "recall", "F1-score": "f1", "ROC-AUC": "roc_auc"}

cv_rows, cv_raw = [], {}
for name, model in best_models.items():
    scores = cross_validate(model, X, y, cv=outer_cv, scoring=scoring, n_jobs=-1)
    cv_raw[name] = scores
    row = {"Model": name}
    for metric in scoring:
        vals = scores[f"test_{metric}"]
        row[metric] = f"{vals.mean():.3f} ± {vals.std():.3f}"
    cv_rows.append(row)

cv_table = pd.DataFrame(cv_rows).set_index("Model")
cv_table.to_csv("model_comparison_cv.csv")
print("Repeated 5-fold cross-validation (mean ± standard deviation over 25 rounds):")
display(cv_table)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, metric in zip(axes, ["Recall", "ROC-AUC"]):
    data = [cv_raw[n][f"test_{metric}"] for n in best_models]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.5,
                    medianprops={"color": "#191919", "lw": 1.5})
    for patch, n in zip(bp["boxes"], best_models):
        patch.set_facecolor(MODEL_COLORS[n]); patch.set_alpha(0.55)
        patch.set_edgecolor(MODEL_COLORS[n])
    ax.set_yticks(range(1, 4), list(best_models))
    ax.set_title(f"{metric} across 25 cross-validation rounds")
    ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "06_cv_stability.png", dpi=200); plt.show()

# ======================================================================
# 9. Decision threshold: trading precision for recall
# ======================================================================
TARGET_RECALL = 0.90
threshold_rows, chosen_thresholds = [], {}

for name, model in best_models.items():
    # Out-of-fold probabilities on the TRAINING set only
    oof = cross_val_predict(model, X_train, y_train, cv=inner_cv, method="predict_proba")[:, 1]
    # Highest threshold that still reaches the recall target on training data
    candidates = np.round(np.arange(0.05, 0.96, 0.01), 2)
    ok = [t for t in candidates if recall_score(y_train, (oof >= t).astype(int)) >= TARGET_RECALL]
    t_star = max(ok) if ok else 0.5
    chosen_thresholds[name] = t_star

    for t, label in [(0.5, "default 0.50"), (t_star, f"screening {t_star:.2f}")]:
        r = evaluate(model, X_test, y_test, threshold=t)
        threshold_rows.append({"Model": name, "Threshold": label,
                               "Recall": round(r["Recall"], 3), "Precision": round(r["Precision"], 3),
                               "F1-score": round(r["F1-score"], 3),
                               "Missed patients (FN)": r["FN"], "False alarms (FP)": r["FP"]})

threshold_table = pd.DataFrame(threshold_rows).set_index(["Model", "Threshold"])
threshold_table.to_csv("threshold_comparison_test.csv")
print(f"Test-set results at the default threshold vs. a screening threshold chosen on training data (target recall >= {TARGET_RECALL:.0%}):")
display(threshold_table)
# Precision and recall as the threshold moves, for the model we favour for screening
focus = "Random Forest"
proba = results[focus]["_proba"]
ts = np.linspace(0.05, 0.95, 91)
rec = [recall_score(y_test, (proba >= t).astype(int)) for t in ts]
prec = [precision_score(y_test, (proba >= t).astype(int), zero_division=1) for t in ts]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ts, rec, lw=2, color="#257de0", label="Recall")
ax.plot(ts, prec, lw=2, color="#f47230", label="Precision")
for t, txt in [(0.5, "default 0.50"), (chosen_thresholds[focus], f"screening {chosen_thresholds[focus]:.2f}")]:
    ax.axvline(t, color="#9c9c9c", ls="--", lw=1)
    ax.text(t + 0.01, 0.42, txt, color="#666666", fontsize=9)
ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score (test set)")
ax.set_ylim(0.4, 1.02)
ax.set_title(f"{focus}: recall vs. precision as the threshold changes")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.tight_layout(); plt.savefig(FIG_DIR / "07_threshold_tradeoff.png", bbox_inches="tight", dpi=200); plt.show()

# ======================================================================
# 10. Which features matter most?
# ======================================================================
def clean(n):  # turn 'cat__cp_4.0' into 'cp_4.0'
    return n.split("__", 1)[1]

lr = best_models["Logistic Regression"]
lr_names = [clean(n) for n in lr.named_steps["prep"].get_feature_names_out()]
lr_coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr_names)
lr_top = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index)[:10][::-1]

rf = best_models["Random Forest"]
rf_names = [clean(n) for n in rf.named_steps["prep"].get_feature_names_out()]
rf_imp = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names)
rf_top = rf_imp.sort_values(ascending=False)[:10][::-1]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].barh(lr_top.index, lr_top.values,
             color=["#257de0" if v > 0 else "#9c9c9c" for v in lr_top.values], height=0.6)
axes[0].axvline(0, color="#666666", lw=1)
axes[0].set_title("Logistic Regression: top 10 coefficients\n(blue = towards disease, grey = towards no disease)", fontsize=11)
axes[1].barh(rf_top.index, rf_top.values, color="#00b894", height=0.6)
axes[1].set_title("Random Forest: top 10 feature importances", fontsize=11)
for ax in axes: ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "08_feature_importance.png", dpi=200); plt.show()

print("Top 5 (Random Forest):", ", ".join(rf_imp.sort_values(ascending=False).index[:5]))
print("Top 5 by |coefficient| (Logistic Regression):", ", ".join(lr_coef.abs().sort_values(ascending=False).index[:5]))

# ======================================================================
# 11. Conclusions
# ======================================================================
