# UPI fraud detector

Scores payments for fraud risk, decides **block, review or allow** by business cost, explains
every flag in plain words, serves it through an API and a web app, and watches itself for drift.
Built as the scoring core of a bank's fraud system, and operated like production.

> **Data caveat.** No real UPI data is public. This project uses **PaySim**, a synthetic
> mobile-money dataset (6.36 million transactions, 0.13% fraud). All results are on simulated
> data and describe this simulator, not real payments.

- **Live app:** https://fraud-detector-bq8fthtrc3tasqbjxt2hhs.streamlit.app/
  (score a transaction, model report, monitoring)
- **Live API:** https://upi-fraud-api-i4tq.onrender.com (interactive docs at
  [/docs](https://upi-fraud-api-i4tq.onrender.com/docs); the free plan sleeps when idle, so the
  first call can take about a minute)
- **Model card:** [MODEL_CARD.md](MODEL_CARD.md) · **Every decision and its evidence:**
  [DECISIONS.md](DECISIONS.md)

## Results

Final numbers on the **test set** (steps 385-408, 425,766 transactions, 320 frauds), scored once,
with the model and thresholds chosen on earlier steps:

| | Model (LightGBM) | Simulator's own rule |
|---|---|---|
| PR-AUC (95% range) | **0.359** (0.308-0.414) | - |
| Frauds caught | **60%** (192 of 320): 67 blocked, 125 sent to review | 0.3% (1 of 320) |
| Blocks that were fraud | 100% (67 of 67) | 100% (1 of 1) |
| Normal payments sent to review | 1,874 (0.47% of all payments) | 0 |
| Cost (missed fraud + friction + review) | **61.3 million** | 632.0 million |
| Cost of allowing everything | 636.9 million | 636.9 million |
| Latency per score, p50 / p95 | 12.7 / 16.2 ms | - |

Costs: a missed fraud costs its amount, a wrongly blocked payment 500, a review 50 (example values
in `config.yaml`). The fraud base rate is 0.075%, so a random model's PR-AUC would be 0.00075.

Model comparison on validation (steps 337-384, 502 frauds), the evidence for choosing LightGBM:

| Model | PR-AUC (95% range) |
|---|---|
| LightGBM, class weights (chosen) | 0.265 (0.226-0.300) |
| LightGBM, SMOTENC / undersampling / none | 0.258 / 0.250 / 0.268 |
| Random forest, class weights | 0.233 (0.197-0.269) |
| Logistic regression, class weights | 0.018 (0.015-0.022) |
| Simulator's rule | 0.001 |

The LightGBM variants are statistically tied; their ranges overlap random forest's. Features that
would score near-perfectly only because of simulator artefacts (balance errors, uncapped share of
balance, hour of day) are measured and kept out of the model: see [DECISIONS.md](DECISIONS.md).

## How it works

```mermaid
flowchart LR
    subgraph Training [Training, offline]
        A[PaySim CSV] --> B[validate<br/>pandera] --> C[Parquet]
        C --> D[time split<br/>train / validation / test]
        D --> E[features<br/>one pipeline]
        E --> F[LightGBM<br/>+ Platt calibration]
        F --> G[cost-based<br/>thresholds]
        G --> H[(saved run<br/>+ MLflow)]
    end
    subgraph Serving [Serving, per payment]
        I[Streamlit app] --> K[predict]
        J[API client] --> L[FastAPI /score] --> K
        H --> K
        K --> M[score, decision,<br/>top 3 reasons, latency]
        N[payment ledger] --> O[FastAPI /history] --> K
    end
    subgraph Monitoring [Monitoring, batch]
        P[live steps replayed<br/>through the API] --> Q[prediction log]
        Q --> R[drift report<br/>PSI + daily results]
        R --> S[retrain, compare,<br/>promote only if better]
    end
    L --> Q
```

1. **Validate and split by time.** Every file is checked against a schema. Data is split by
   time step, never at random: train 1-336, validation 337-384, test 385-408, later steps are
   "live" traffic.
2. **Features** (`src/features.py`, the only place features are built): amount, type, share of
   balance sent (capped at 1.0), whether it empties the sender, how many earlier payments the payee
   received, and how many new senders the payee had in the last 24 steps. Nothing uses
   information from after the payment.
3. **Model.** LightGBM with class weights, tuned with time-aware folds, calibrated so a score is a
   probability.
4. **Thresholds by cost.** Block and review cut-offs minimise total cost on validation steps,
   within limits of 0.1% blocked and 0.5% reviewed.
5. **Explanations.** SHAP gives the top three reasons for every flagged payment, in words such as
   "sent 100% of balance".
6. **Serving.** `predict()` is the one scoring function; the API and the app both use it. The API
   validates input strictly, names the wrong field, logs every request as JSON with a request id,
   and keeps payee history current from settled payments (`POST /history`).
7. **Monitoring.** Later steps are replayed through the API; a report compares live inputs and
   scores with training (PSI) and shows labelled results per day. A retraining script trains a
   challenger and promotes it only if it beats the current model on the same unseen rows.

## Run it

Requires Python 3.14. Commands are for PowerShell on Windows; on macOS or Linux use
`.venv/bin/python`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Download PaySim from Kaggle by hand and save it as `data/raw/paysim.csv`. Then:

```powershell
.venv\Scripts\python -m src.load              # validate the CSV and write Parquet
.venv\Scripts\python -m src.sample            # 10% development sample (by payee)
.venv\Scripts\python -m src.train             # compare models and imbalance methods (MLflow)
.venv\Scripts\python -m src.tune              # random search with time-aware folds
.venv\Scripts\python -m src.train --final --data full   # fit, calibrate, pick thresholds, save
.venv\Scripts\python -m src.train --demo      # small model bundle for the app
.venv\Scripts\python -m src.train --test      # score the test set (refuses a second time)
```

Serve and use it:

```powershell
.venv\Scripts\python -m uvicorn src.api:app --port 8000   # API, docs at /docs
.venv\Scripts\python -m streamlit run app/streamlit_app.py  # the app
docker compose up --build                                   # both, from one image
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" `
  -d '{\"step\": 400, \"type\": \"CASH_OUT\", \"amount\": 181.0, \"nameOrig\": \"C1\", \"oldbalanceOrg\": 181.0, \"nameDest\": \"C553264065\"}'
```

Operate it:

```powershell
.venv\Scripts\python -m src.monitor --demo         # replay live steps, write the drift report
.venv\Scripts\python -m src.retrain --dry-run      # train a challenger and compare, no promotion
.venv\Scripts\python -m pytest -q                  # 240 tests, including a quality gate
.venv\Scripts\ruff check .                         # lint
```

The app and the tests need no data download: they use the committed demo bundle in `app/demo/`.

## API

| Endpoint | What it does |
|---|---|
| `POST /score` | One payment: `step, type, amount, nameOrig, oldbalanceOrg, nameDest`. Returns score, decision, reasons, model version, latency. |
| `POST /score/batch` | Up to 100 payments, each scored as `/score` would. |
| `POST /history` | Settled payments from the ledger, so later payee counts include them. Off (403) on the public server. |
| `GET /health` | Status and model version. |
| `GET /model-info` | Model, thresholds and validation metrics. |

Only fields known before the payment are accepted; any other field is rejected with its name.

## Deployment

- **App:** Streamlit Community Cloud, from this repository, using the committed demo bundle.
- **API:** Render free plan, from the `Dockerfile` (blueprint in `render.yaml`). Public and
  read-only: `POST /history` is switched off. The free plan sleeps after 15 idle minutes, so the
  first call can take about a minute. On its 0.1 CPU an allowed payment scores in about 13 ms and
  a flagged one, with its three reasons, in about 230-315 ms.
- **CI:** GitHub Actions runs ruff, all tests and a Docker build with a health check on every push.

## Project layout

```
config.yaml        every setting: paths, split steps, features, model, costs, thresholds
src/               schema, load, sample, split, features, imbalance, train, tune, evaluate,
                   threshold, explain, registry, predict, api, log, monitor, retrain
app/               Streamlit app and its demo bundle (model, examples, reports)
tests/             one test file per module, API, app and a quality gate
notebooks/eda.ipynb  exploration only (training steps)
Dockerfile, docker-compose.yml, render.yaml, .github/workflows/ci.yml
DECISIONS.md       every choice, its alternative and the evidence
MODEL_CARD.md      what the model is for, how good it is, and where it fails
```

## Limitations

- **Synthetic data.** PaySim has artefacts a real system would not: frauds send exactly their
  whole balance, fraud continues steadily at night, and the last day is all fraud. The model was
  kept away from the strongest artefacts, but its numbers still describe the simulator.
- **Few signals.** No device, location, account age or network features; real systems use many.
- **No streaming.** Payments are scored one request at a time; there is no Kafka-style stream.
- **Review capacity.** Thresholds were tuned at about 0.08% fraud. In later steps fraud rose to
  about 1% and the same thresholds flagged 1.56% of payments, three times the review limit the
  costs assume. Thresholds need re-tuning when the fraud rate moves.
- **Labels arrive at once here.** In a bank, fraud labels come weeks later.

See [MODEL_CARD.md](MODEL_CARD.md) for the full list.
