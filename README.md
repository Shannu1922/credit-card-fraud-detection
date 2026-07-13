# Credit Card Fraud Detection

Detecting fraudulent credit-card transactions on a **highly imbalanced** dataset
(fraud is only **0.172%** of all transactions). This is an end-to-end, reproducible ML
project: exploratory analysis, principled class-imbalance handling, three models
(Logistic Regression, Random Forest, XGBoost), and evaluation with the metrics that
actually matter under imbalance — **precision, recall, ROC-AUC, and PR-AUC — never
accuracy**.

<p align="center">
  <img src="images/pr_curves.png" width="46%" alt="Precision-Recall curves"/>
  <img src="images/roc_curves.png" width="46%" alt="ROC curves"/>
</p>

---

## Why not accuracy?

With a 0.172% fraud rate, a model that predicts **"never fraud"** is **99.83% accurate**
and catches **zero fraud**. Accuracy is useless here. This project optimizes for and
reports:

| Metric | Question it answers | Why it matters |
|--------|--------------------|----------------|
| **Recall** | Of all real fraud, how much did we catch? | Missed fraud = direct financial loss |
| **Precision** | Of flagged transactions, how many were truly fraud? | False alarms = review cost + customer friction |
| **PR-AUC** | How good is the precision/recall trade-off overall? | **The headline metric** under extreme imbalance |
| **ROC-AUC** | How well are classes ranked? | Useful, but optimistic when negatives dominate |

---

## Results

The table and charts below were produced by running the full pipeline end-to-end.

> [!IMPORTANT]
> **These committed numbers come from a synthetic surrogate dataset**, not the real
> Kaggle file. The real `creditcard.csv` (~150 MB) is licensed and **not committed** to
> this repo, so the pipeline falls back to a generated stand-in with the **same schema
> and ~0.17% imbalance** — this keeps the repo runnable out-of-the-box and makes the
> charts *genuine model output*. **Drop the real CSV into `data/` and re-run to get the
> true numbers.** On the real dataset, tree ensembles typically reach **PR-AUC ≈
> 0.80–0.87**.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|-----|---------|--------|
| **XGBoost** | 0.758 | 0.806 | 0.781 | 0.999 | **0.869** |
| Logistic Regression | 0.273 | 0.871 | 0.415 | 0.993 | 0.796 |
| Random Forest | 0.857 | 0.387 | 0.533 | 0.998 | 0.726 |

*(Ranked by PR-AUC. Metrics at the default 0.5 threshold; the notebook also demonstrates
threshold tuning — e.g. maximizing precision subject to recall ≥ 0.85.)*

**Reading the results:** XGBoost gives the best precision/recall balance. Logistic
Regression leans high-recall / low-precision (catches most fraud but with many false
alarms). Random Forest is the opposite at the 0.5 cutoff (precise but conservative) —
which is exactly why the **threshold is a business decision**, not a fixed 0.5.

### Confusion matrices
![Confusion matrices](images/confusion_matrices.png)

### Exploratory data analysis
<p align="center">
  <img src="images/class_distribution.png" width="80%" alt="Class distribution"/>
</p>

| Amount by class | Feature correlations |
|:---:|:---:|
| ![Amount distribution](images/amount_distribution.png) | ![Correlation heatmap](images/correlation_heatmap.png) |

---

## Approach

1. **EDA** — quantify the imbalance, inspect `Amount`/`Time`, check correlations. The
   `V1`–`V28` features are anonymized PCA components (already standardized); only `Time`
   and `Amount` need scaling.
2. **Preprocessing** — `StandardScaler` on `Time` and `Amount`; a **stratified**
   70/30 train/test split so the test set keeps a realistic fraud rate.
3. **Class-imbalance handling** — applied to the **training set only** (never the test
   set, to avoid leakage):
   - **SMOTE** — synthesizes new minority (fraud) samples by interpolation.
   - **Random undersampling** — shown as a faster comparison strategy.
   - Plus model-level weighting (`class_weight="balanced"` / `scale_pos_weight`).
4. **Models** — Logistic Regression (interpretable baseline), Random Forest, XGBoost.
5. **Evaluation** — precision / recall / F1 / ROC-AUC / **PR-AUC**, ROC + PR curves,
   confusion matrices, and a threshold-tuning demonstration.

---

## Project structure

```
credit-card-fraud-detection/
├─ notebooks/
│  └─ fraud_detection.ipynb   # Fully-commented, pre-executed EDA → modeling → evaluation
├─ src/
│  ├─ make_demo_data.py       # Generates the synthetic surrogate (same schema as Kaggle)
│  └─ run_pipeline.py         # Scripted pipeline that regenerates all charts + metrics
├─ images/                    # Charts rendered by the pipeline (used in this README)
├─ results/                   # metrics.csv / metrics.md
├─ data/                      # Put creditcard.csv here (git-ignored; not committed)
├─ requirements.txt
└─ README.md
```

---

## Getting started

### 1. Install
```bash
git clone https://github.com/Shannu1922/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Recommended) Get the real dataset
Download `creditcard.csv` from Kaggle and place it in `data/`:

> https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Without it, the code auto-generates a synthetic surrogate so everything still runs.

### 3. Run
```bash
# Option A — the notebook (recommended; already has outputs baked in)
jupyter notebook notebooks/fraud_detection.ipynb

# Option B — regenerate all charts + metrics from the command line
python src/run_pipeline.py
```

---

## Dataset

The [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
contains **284,807** transactions by European cardholders over two days in September
2013, of which **492 (0.172%)** are fraud. Features `V1`–`V28` are PCA-transformed for
confidentiality; `Time` and `Amount` are the only raw features. Released under
Open Database License (ODbL) by the ULB Machine Learning Group.

---

## Key takeaways

- **Metric choice is the whole game** under imbalance — report PR-AUC, recall, and
  precision, not accuracy.
- **Resample the training set only.** SMOTE lifts recall without leaking into the test
  set; the test set must stay realistically imbalanced.
- **The decision threshold is a business lever** — tune it to the relative cost of a
  missed fraud vs. a false alarm rather than defaulting to 0.5.

## License

MIT — see below. Dataset is under ODbL and is not redistributed here.
