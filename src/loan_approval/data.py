"""Data loading and a synthetic generator so the repo is runnable end to
end without shipping the original dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from loan_approval.schema import ALL_FEATURES, TARGET

RAW_TO_CLEAN = {
    "Gender": "gender",
    "Married": "married",
    "Dependents": "dependents",
    "Education": "education",
    "Self_Employed": "self_employed",
    "ApplicantIncome": "applicant_income",
    "CoapplicantIncome": "coapplicant_income",
    "LoanAmount": "loan_amount",
    "Loan_Amount_Term": "loan_amount_term",
    "Credit_History": "credit_history",
    "Property_Area": "property_area",
    "Loan_Status": TARGET,
}


def load_dataset(path: str) -> pd.DataFrame:
    """Load the classic loan CSV (Kaggle schema) and conform column names."""
    df = pd.read_csv(path).rename(columns=RAW_TO_CLEAN)
    if TARGET in df.columns and df[TARGET].dtype == object:
        df[TARGET] = (df[TARGET] == "Y").astype(int)
    return df[[c for c in [*ALL_FEATURES, TARGET] if c in df.columns]]


def synthetic_dataset(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Generate a dataset with the same schema and a learnable signal:
    approval driven mainly by credit history, income-to-loan ratio, and
    property area, plus noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "gender": rng.choice(["Male", "Female"], n),
            "married": rng.choice(["Yes", "No"], n),
            "dependents": rng.choice(["0", "1", "2", "3+"], n),
            "education": rng.choice(["Graduate", "Not Graduate"], n, p=[0.75, 0.25]),
            "self_employed": rng.choice(["Yes", "No"], n, p=[0.15, 0.85]),
            "property_area": rng.choice(["Urban", "Semiurban", "Rural"], n),
            "applicant_income": rng.lognormal(8.5, 0.5, n).round(0),
            "coapplicant_income": rng.lognormal(6.0, 1.5, n).round(0),
            "loan_amount": rng.lognormal(4.9, 0.4, n).round(0),
            "loan_amount_term": rng.choice([360.0, 180.0, 120.0], n, p=[0.8, 0.15, 0.05]),
            "credit_history": rng.choice([1, 0], n, p=[0.84, 0.16]),
        }
    )
    income_ratio = (df.applicant_income + df.coapplicant_income) / (df.loan_amount * 1000)
    score = (
        2.2 * df.credit_history
        + 5.0 * income_ratio.clip(0, 1)
        + 0.3 * (df.property_area == "Semiurban")
        + rng.normal(0, 0.35, n)
    )
    df[TARGET] = (score > 2.4).astype(int)
    # realistic missingness
    missingness = [("gender", 0.02), ("self_employed", 0.05), ("loan_amount", 0.03), ("credit_history", 0.08)]
    for col, p in missingness:
        df.loc[rng.random(n) < p, col] = None
    return df
