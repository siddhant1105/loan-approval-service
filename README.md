# Loan Approval Service

A production ML service for loan approval prediction: reproducible training pipeline with a hard quality gate, versioned model artifacts, and a validated FastAPI inference API. Containerized, tested end to end, CI on every push.

> Evolved from a graduate ML course project (notebook-based EDA + modeling on the classic loan dataset) into a deployable service. The original exploratory work lives in `notebooks/legacy/`.

## Architecture

```
CSV / synthetic data ──> train.py ──> quality gate (ROC-AUC >= 0.75)
                                          │ pass
                                          ▼
                              artifacts/model.joblib + manifest.json
                                          │
                                          ▼
                      FastAPI (/predict, /health, /model)  <── Docker
```

Design decisions that matter:

- **Schema as single source of truth.** `schema.py` defines features once; training and serving both import it, so the API and model can never drift.
- **Preprocessing inside the artifact.** Imputation and encoding live in the sklearn Pipeline, so the persisted model takes raw requests. No transform code to keep in sync at serve time.
- **Quality gate.** Training refuses to publish a model below ROC-AUC 0.75. A bad run fails loudly instead of silently shipping a worse model.
- **Model manifest.** Every artifact ships with metrics, data source, timestamp, and a content hash; `/model` exposes it as a model card, `/predict` responses carry the model version.
- **Validated boundary.** Pydantic rejects malformed applications (negative amounts, unknown categories) with 422s before they reach the model.

## Quick start

```bash
pip install -e ".[dev]"

# Train (synthetic data by default; pass --data loan.csv for the real dataset)
python -m loan_approval.train

# Serve
uvicorn loan_approval.api:app --port 8000

# Predict
curl -s localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "gender": "Female", "married": "Yes", "dependents": "1",
  "education": "Graduate", "self_employed": "No", "property_area": "Urban",
  "applicant_income": 5400, "coapplicant_income": 1200,
  "loan_amount": 140, "loan_amount_term": 360, "credit_history": 1
}'
```

Or with Docker:

```bash
docker build -t loan-approval-service . && docker run -p 8000:8000 loan-approval-service
```

## Tests

```bash
pytest
```

Covers the synthetic data contract, the training quality gate, API health, valid predictions, input rejection, and a model sanity check (strong applicants must score above weak ones).

## Limitations and next steps

- The bundled generator produces synthetic data; metrics on it (ROC-AUC ~0.76) validate the pipeline, not real-world performance. Train with `--data` on the actual dataset for real metrics.
- Fairness: features like gender are included to mirror the original dataset; a production lender would need a bias audit and likely feature removal before use. This is a deliberate discussion point, not an oversight.
- Roadmap: model registry (MLflow) instead of local artifacts, drift monitoring on prediction inputs, and batch scoring endpoint.
