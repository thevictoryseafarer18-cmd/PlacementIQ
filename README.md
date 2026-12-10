# PlacementIQ

A runnable placement-probability product and regularization teaching lab. Backend is FastAPI + CPU PyTorch; frontend is React 18 / Vite / TypeScript. Use Python 3.11 for the supported backend environment.

## Quick start

```bash
cd placementiq
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt  # requirements points pip at the CPU-only PyTorch wheel index
python -m backend.ml.train --epochs 35 --seeds 5
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
cd placementiq/frontend
npm install
npm run dev -- --host 0.0.0.0
```

Vite proxies `/api` to `http://localhost:8000`. If `data/placement.csv` is absent the backend creates a deterministic 600-row synthetic placement dataset at runtime. For a fast demo without training, the API startup bootstraps a small final model and its artifacts. `python -m backend.ml.train` runs the full multi-seed benchmark and writes `artifacts/metrics.json`.

## Data and model notes

The loader supports the common Campus Recruitment aliases (`ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`, `status`, etc.) and richer profiles. Categorical expansion and numeric standardization are fitted using only the training partition. The 70/15/15 stratified split and model seed schedule are fixed and shared across the benchmark. The final model uses BCE-with-logits, Adam weight decay, dropout and validation-loss early stopping with best-state restoration. No BatchNorm is used: small tabular batches make its batch statistics noisy and less representative at inference.

Per-person explanations use a reference-profile perturbation decomposition: each feature is changed from the training median/mode one at a time, and the signed logit shift is distributed through the logistic link. This is intentionally lightweight and additive-attribution-like, not causal. Global permutation importance and calibration diagnostics are computed on validation data.

## Routes

All versioned routes are under `/api/v1`: `POST /predict`, `POST /whatif`, `GET /metrics`, `GET /curves/{model}`, `GET /weights/{model}`, `GET /lab/train` (SSE), and `GET /health`.
