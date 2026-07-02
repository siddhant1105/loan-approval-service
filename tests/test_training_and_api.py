"""End-to-end tests: train on synthetic data, hit the API with the artifact."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from fastapi.testclient import TestClient

from loan_approval.data import synthetic_dataset
from loan_approval.schema import ALL_FEATURES, TARGET
from loan_approval.train import train

VALID_APPLICATION = {
    "gender": "Female",
    "married": "Yes",
    "dependents": "1",
    "education": "Graduate",
    "self_employed": "No",
    "property_area": "Urban",
    "applicant_income": 5400,
    "coapplicant_income": 1200,
    "loan_amount": 140,
    "loan_amount_term": 360,
    "credit_history": 1,
}


def test_synthetic_dataset_schema():
    df = synthetic_dataset(n=500)
    assert list(df.columns) == [*ALL_FEATURES, TARGET]
    assert df[TARGET].isin([0, 1]).all()
    assert 0.1 < df[TARGET].mean() < 0.9  # both classes present


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    manifest = train(data_path=None, out_dir=out)
    return out, manifest


def test_training_meets_quality_gate(artifacts):
    _, manifest = artifacts
    assert manifest["metrics"]["roc_auc"] >= 0.75
    assert (Path(artifacts[0]) / "model.joblib").exists()


@pytest.fixture()
def client(artifacts, monkeypatch):
    out, _ = artifacts
    monkeypatch.setenv("MODEL_DIR", str(out))
    import importlib

    from loan_approval import api

    importlib.reload(api)
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid(client):
    resp = client.post("/predict", json=VALID_APPLICATION)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["approval_probability"] <= 1.0
    assert isinstance(body["approved"], bool)


def test_predict_rejects_bad_input(client):
    bad = dict(VALID_APPLICATION, loan_amount=-5)
    assert client.post("/predict", json=bad).status_code == 422

    bad = dict(VALID_APPLICATION, property_area="Mars")
    assert client.post("/predict", json=bad).status_code == 422


def test_strong_vs_weak_applicant_ordering(client):
    strong = dict(VALID_APPLICATION, credit_history=1, applicant_income=12000, loan_amount=80)
    weak = dict(VALID_APPLICATION, credit_history=0, applicant_income=1500, loan_amount=400)
    p_strong = client.post("/predict", json=strong).json()["approval_probability"]
    p_weak = client.post("/predict", json=weak).json()["approval_probability"]
    assert p_strong > p_weak  # sanity: model learned the signal direction
