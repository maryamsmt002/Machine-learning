import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    f1_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(BASE_DIR, "clean")
MODEL_PATH = os.path.join(BASE_DIR, "sahulat_model.joblib")


def train():
    payments = pd.read_csv(os.path.join(CLEAN_DIR, "payments.csv"))
    bookings = pd.read_csv(os.path.join(CLEAN_DIR, "bookings.csv"))
    services = pd.read_csv(os.path.join(CLEAN_DIR, "services.csv"))

    b_cols = [
        "booking_id", "customer_id", "provider_id", "service_id", "area",
        "booked_at", "scheduled_for", "quoted_price_pkr", "channel",
    ]
    b_cols = [c for c in b_cols if c in bookings.columns]

    df = payments.merge(bookings[b_cols], on="booking_id", how="left", suffixes=("", "_booking"))
    df = df.merge(
        services[["service_id", "category", "service_name", "min_price_pkr", "max_price_pkr"]],
        on="service_id",
        how="left",
    )

    for c in ["amount_pkr", "quoted_price_pkr", "min_price_pkr", "max_price_pkr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["paid_at"] = pd.to_datetime(df["paid_at"], errors="coerce")
    df["booked_at"] = pd.to_datetime(df["booked_at"], errors="coerce")

    df["amount_to_quoted_ratio"] = df["amount_pkr"] / df["quoted_price_pkr"].replace(0, np.nan)
    df["amount_to_service_max_ratio"] = df["amount_pkr"] / df["max_price_pkr"].replace(0, np.nan)
    df["amount_minus_quoted"] = df["amount_pkr"] - df["quoted_price_pkr"]
    df["above_service_max"] = np.where(
        df["max_price_pkr"].isna(), np.nan,
        (df["amount_pkr"] > df["max_price_pkr"]).astype(float),
    )
    df["below_service_min"] = np.where(
        df["min_price_pkr"].isna(), np.nan,
        (df["amount_pkr"] < df["min_price_pkr"]).astype(float),
    )
    df["paid_hour"] = df["paid_at"].dt.hour
    df["paid_dow"] = df["paid_at"].dt.dayofweek
    df["payment_delay_hours"] = (
        df["paid_at"] - df["booked_at"]
    ).dt.total_seconds() / 3600.0

    feats = [
        "method", "amount_pkr", "quoted_price_pkr", "min_price_pkr", "max_price_pkr",
        "amount_to_quoted_ratio", "amount_to_service_max_ratio", "amount_minus_quoted",
        "above_service_max", "below_service_min", "paid_hour", "paid_dow",
        "payment_delay_hours", "channel", "area", "category",
    ]
    feats = [c for c in feats if c in df.columns]

    X = df[feats].copy()
    y = pd.to_numeric(df["is_flagged_fraud"], errors="coerce").fillna(0).astype(int)

    num_cols = [c for c in feats if X[c].dtype != "object"]
    cat_cols = [c for c in feats if X[c].dtype == "object"]

    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    strat = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(X_train, y_train)
    classes = list(model.classes_)
    probs = model.predict_proba(X_test)[:, classes.index(1) if 1 in classes else -1]

    best_th, best_f1 = 0.3, 0.0
    for th in np.arange(0.10, 0.91, 0.05):
        f1 = f1_score(y_test, (probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_th = float(round(th, 2))

    preds = (probs >= best_th).astype(int)

    print(f"Rows: {len(df)} | Fraud positives: {int(y.sum())} ({y.mean()*100:.2f}%)")
    print(f"Chosen threshold: {best_th:.2f} (F1: {best_f1:.3f})")
    print(classification_report(y_test, preds, zero_division=0))
    print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
    print("PR-AUC :", round(average_precision_score(y_test, probs), 4))

    bundle = {
        "model": model,
        "feature_cols": feats,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "threshold": best_th,
        "task": "fraud",
        "target": "is_flagged_fraud",
    }
    joblib.dump(bundle, MODEL_PATH)
    print("Saved:", MODEL_PATH)


if __name__ == "__main__":
    train()