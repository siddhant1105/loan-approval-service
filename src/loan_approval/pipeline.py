"""Model pipeline definition. Preprocessing lives inside the sklearn
Pipeline so the persisted artifact is fully self-contained: raw request
in, probability out, no separate transform code to keep in sync."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from loan_approval.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline(random_state: int = 42) -> Pipeline:
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])

    preprocess = ColumnTransformer(
        [
            ("cat", categorical, CATEGORICAL_FEATURES),
            ("num", numeric, NUMERIC_FEATURES),
        ]
    )

    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.05,
                    random_state=random_state,
                ),
            ),
        ]
    )
