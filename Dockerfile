FROM python:3.11-slim AS base

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir .

# Train at build time so the image is self-contained for the demo.
# In production, mount MODEL_DIR from a model registry instead.
RUN python -m loan_approval.train --out /app/artifacts

ENV MODEL_DIR=/app/artifacts
EXPOSE 8000

# Run as non-root
RUN useradd --create-home appuser
USER appuser

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "loan_approval.api:app", "--host", "0.0.0.0", "--port", "8000"]
