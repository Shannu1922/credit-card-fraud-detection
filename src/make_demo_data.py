"""
Generate a SYNTHETIC surrogate for the Kaggle `creditcard.csv` dataset.

Why this exists
---------------
The real dataset (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) is
~150 MB, licensed, and must be downloaded manually — so it is NOT committed to
this repo. This script produces a small stand-in with the *same schema* and a
similar extreme class imbalance (~0.17% fraud) so that:

  * the notebook / pipeline run end-to-end with zero manual setup, and
  * the example charts in the README are genuine model output.

IMPORTANT: numbers produced from this surrogate are for DEMONSTRATION ONLY and
do not represent performance on the real data. Drop the real `creditcard.csv`
into `data/` to reproduce the true results.

Schema matches the real file exactly:
    Time, V1..V28 (PCA components), Amount, Class  (Class: 1 = fraud, 0 = legit)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 60_000          # small enough to commit-friendly runtime
FRAUD_RATE = 0.0017         # ~0.17%, mirroring the real dataset


def make_demo_dataframe(
    n_samples: int = N_SAMPLES,
    fraud_rate: float = FRAUD_RATE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return a DataFrame shaped like creditcard.csv with overlapping classes.

    Fraud is made detectable but NOT trivially separable: a subset of the 28
    'V' components are mean-shifted for the fraud class and heavy Gaussian noise
    is added, so models land at believable (not perfect) precision/recall.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = max(1, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud

    # 28 PCA-like components, standard-normal for the legit class.
    legit = rng.normal(0.0, 1.0, size=(n_legit, 28))

    # Fraud class: shift ~8 of the components and widen variance, then add noise
    # so the decision boundary is fuzzy (realistic overlap between classes).
    fraud = rng.normal(0.0, 1.2, size=(n_fraud, 28))
    shifted = rng.choice(28, size=8, replace=False)
    fraud[:, shifted] += rng.normal(2.2, 0.6, size=(1, 8))
    fraud += rng.normal(0.0, 1.6, size=fraud.shape)  # overlap noise

    v = np.vstack([legit, fraud])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    # Time: seconds over a ~2-day window. Amount: right-skewed, fraud slightly higher.
    time = rng.uniform(0, 172_792, size=n_samples)
    amount = rng.gamma(shape=2.0, scale=40.0, size=n_samples)
    amount[y == 1] *= rng.uniform(1.1, 1.8, size=n_fraud)

    cols = {"Time": time}
    for i in range(28):
        cols[f"V{i + 1}"] = v[:, i]
    cols["Amount"] = amount
    cols["Class"] = y

    df = pd.DataFrame(cols)
    # Shuffle so fraud rows are not all at the end.
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


if __name__ == "__main__":
    import pathlib

    out = pathlib.Path(__file__).resolve().parents[1] / "data" / "creditcard_demo.csv"
    df = make_demo_dataframe()
    df.to_csv(out, index=False)
    frauds = int(df["Class"].sum())
    print(f"Wrote {out}")
    print(f"  rows={len(df):,}  fraud={frauds}  fraud_rate={frauds / len(df):.4%}")
