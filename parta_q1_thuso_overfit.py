"""
DSB182 Data Science 2 - SS2 - Part A
============================================================
PROVIDED SCRIPT - CONTAINS DELIBERATE DEFECTS

Context
-------
This is the script the Thuso Bank analytics team rushed into production for
SS1. It trains a feed-forward Neural Network to predict the probability that a
personal-loan applicant will DEFAULT (1) or REPAY (0). Six months after
deployment the model's live performance has degraded badly: it reports very
high accuracy on the data it was trained on, yet in production it misses a
large share of genuine defaults while declining many creditworthy applicants.

Your task (see the SS2 brief, Part A) is to identify the methodological and
coding defects in this script, explain WHY each is a problem in this lending
context, and submit a corrected, runnable version together with a defect log.

NOTE: The dataset below is a small SYNTHETIC stand-in. It is intentionally messy 
(mixed types, missing values, and a strong class imbalance) so that the data-handling 
defects are reproducible. Do NOT "fix" the data generator itself - fix the way the script HANDLES it.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ----------------------------------------------------------------------------
# 1. Build a synthetic Thuso Bank dataset (do not modify this block)
# ----------------------------------------------------------------------------
def make_thuso_dataset(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    income = rng.normal(28000, 12000, n).clip(3000, None)          # rand / month
    age = rng.integers(19, 70, n)
    loan_amount = rng.normal(85000, 40000, n).clip(5000, None)      # rand
    term_months = rng.choice([12, 24, 36, 48, 60], n)
    bureau_score = rng.normal(620, 90, n).clip(300, 850)
    missed_payments = rng.poisson(0.6, n)
    employment_type = rng.choice(
        ["permanent", "contract", "self_employed", "unemployed"],
        n, p=[0.62, 0.18, 0.14, 0.06])
    province = rng.choice(
        ["GP", "WC", "KZN", "EC", "FS", "LP", "MP", "NW", "NC"], n)

    # latent default risk (defaulters are the minority class ~ 9%)
    logit = (-3.4
             - 0.000035 * (income - 28000)
             + 0.0000065 * (loan_amount - 85000)
             - 0.011 * (bureau_score - 620)
             + 0.85 * missed_payments
             + (employment_type == "unemployed") * 1.3
             + (employment_type == "self_employed") * 0.4)
    prob = 1 / (1 + np.exp(-logit))
    defaulted = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(dict(
        customer_id=np.arange(100000, 100000 + n),
        income=income, age=age, loan_amount=loan_amount,
        term_months=term_months, bureau_score=bureau_score,
        missed_payments=missed_payments, employment_type=employment_type,
        province=province, defaulted=defaulted))

    # inject missing values into a couple of columns
    df.loc[rng.choice(n, 220, replace=False), "income"] = np.nan
    df.loc[rng.choice(n, 140, replace=False), "bureau_score"] = np.nan
    return df


data = make_thuso_dataset()
print("Class balance:\n", data["defaulted"].value_counts(normalize=True))


# ----------------------------------------------------------------------------
# 2. "Prepare" the data
# ----------------------------------------------------------------------------
# drop any row that has a missing value anywhere
data = data.dropna()

# encode the categorical columns as integers
le = LabelEncoder()
data["employment_type"] = le.fit_transform(data["employment_type"])
data["province"] = le.fit_transform(data["province"])

# features and target (customer_id kept as a feature)
X = data.drop(columns=["defaulted"]).values
y = data["defaulted"].values

# scale every feature, then split
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0)


# ----------------------------------------------------------------------------
# 3. Build the network
# ----------------------------------------------------------------------------
model = keras.Sequential([
    layers.Dense(512, activation="relu", input_shape=(X_train.shape[1],)),
    layers.Dense(512, activation="relu"),
    layers.Dense(512, activation="relu"),
    layers.Dense(256, activation="relu"),
    layers.Dense(1, activation="relu"),
])

model.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.5),
    loss="mse",
    metrics=["accuracy"])


# ----------------------------------------------------------------------------
# 4. Train
# ----------------------------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),   # the held-out set is watched every epoch
    epochs=300,
    batch_size=32,
    verbose=0)


# ----------------------------------------------------------------------------
# 5. "Evaluate"
# ----------------------------------------------------------------------------
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

print(f"Training accuracy: {train_acc:.3f}")
print(f"Test accuracy:     {test_acc:.3f}")
print("Model is ready for production." if train_acc > 0.95 else "Keep training.")
