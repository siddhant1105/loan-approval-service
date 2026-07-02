"""Single source of truth for the loan application schema.

Training and serving both import from here, so the model and the API can
never drift apart on feature names, types, or allowed categories.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CATEGORICAL_FEATURES = [
    "gender",
    "married",
    "dependents",
    "education",
    "self_employed",
    "property_area",
]

NUMERIC_FEATURES = [
    "applicant_income",
    "coapplicant_income",
    "loan_amount",
    "loan_amount_term",
    "credit_history",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "loan_approved"


class LoanApplication(BaseModel):
    """One loan application, validated at the API boundary."""

    gender: Literal["Male", "Female"] | None = None
    married: Literal["Yes", "No"] | None = None
    dependents: Literal["0", "1", "2", "3+"] | None = None
    education: Literal["Graduate", "Not Graduate"] | None = None
    self_employed: Literal["Yes", "No"] | None = None
    property_area: Literal["Urban", "Semiurban", "Rural"] | None = None

    applicant_income: float = Field(ge=0)
    coapplicant_income: float = Field(ge=0, default=0.0)
    loan_amount: float = Field(gt=0, description="Requested amount in thousands")
    loan_amount_term: float = Field(gt=0, default=360.0, description="Term in months")
    credit_history: Literal[0, 1] | None = Field(
        default=None, description="1 = meets credit history guidelines"
    )


class PredictionResponse(BaseModel):
    approved: bool
    approval_probability: float = Field(ge=0, le=1)
    model_version: str
