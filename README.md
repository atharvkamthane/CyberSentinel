# CyberSentinel Hybrid IDS Demo

CyberSentinel is a local intrusion-detection demonstration for CIC-IDS CSV traffic data. It trains a benign-only anomaly detection pipeline, serves online predictions through a FastAPI service, replays labelled dataset rows as events, and visualizes scored traffic in a browser dashboard.

The pipeline uses a TensorFlow/Keras autoencoder to compute reconstruction error and a scikit-learn One-Class SVM over the autoencoder latent representation. Incoming events are scored by both detectors and returned with prediction metadata for the dashboard.

## Features

- Trains a benign-only anomaly detector from CSV files with a `Label` column.
- Supports optional held-out attack labels during training with `--holdout-attack-labels`.
- Saves reusable inference artifacts: `autoencoder.keras`, `ocsvm.joblib`, `scaler.joblib`, and `meta.json`.
- Evaluates saved artifacts against labelled CSV traffic.
- Serves scored event ingestion through a FastAPI API.
- Replays CIC-IDS CSV rows to the API at a controlled event rate.
- Supports synthetic replay perturbations using Gaussian noise and feature spikes.
- Provides a browser dashboard that polls recent scored events and plots reconstruction error over time.

## Architecture

```mermaid
flowchart LR
    CSV[CIC-IDS CSV files] --> Train[app.py train]
    Train --> Artifacts[artifacts/]
    Artifacts --> Detector[inference.py Detector]
    Detector --> API[blue_server.py FastAPI service]
    Replay[red_replay.py] --> API
    API --> Dashboard[dashboard/]
```

## Technology

| Area | Implementation |
| --- | --- |
| Language | Python, HTML, CSS, JavaScript |
| Data processing | pandas, NumPy |
| Machine learning | TensorFlow/Keras, scikit-learn, joblib |
| API | FastAPI, Uvicorn, Pydantic |
| HTTP client | requests |
| Dashboard charting | Chart.js |

## Project Structure

```text
.
|-- app.py
|-- blue_server.py
|-- inference.py
|-- red_replay.py
|-- run_hybrid_test.py
|-- create_notebook.py
|-- requirements.txt
|-- run_demo.md
|-- run_pipeline.txt
|-- schema.json
|-- start_demo.bat
|-- autoencoder1.ipynb
|-- hybrid_ids_pipeline.ipynb
|-- svm2.ipynb
|-- svm3.ipynb
|-- artifacts/
|   |-- autoencoder.keras
|   |-- meta.json
|   |-- ocsvm.joblib
|   `-- scaler.joblib
|-- dashboard/
|   |-- index.html
|   |-- script.js
|   `-- styles.css
`-- *.pcap_ISCX.csv
```

## Installation

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The training, evaluation, and replay commands expect CIC-IDS CSV files with a `Label` column.

## Training

Train the autoencoder, One-Class SVM, scaler, and metadata artifacts:

```bash
python app.py train --data-dir . --out-dir artifacts --rows-per-file 20000 --epochs 10 --holdout-attack-labels "DDoS,PortScan"
```

Training options include:

- `--data-dir`
- `--out-dir`
- `--rows-per-file`
- `--seed`
- `--benign-label`
- `--holdout-attack-labels`
- `--epochs`
- `--batch-size`
- `--threshold-percentile`
- `--ocsvm-nu`
- `--ocsvm-gamma`

## Evaluation

Evaluate saved artifacts on labelled CSV traffic:

```bash
python app.py eval --data-dir . --model-dir artifacts --rows-per-file 20000
```

The evaluation command prints reports for reconstruction-threshold detection and latent One-Class SVM detection.

## API

Start the Blue Team API service:

```bash
python blue_server.py --model-dir artifacts --host 127.0.0.1 --port 8000
```

Available endpoints:

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns service status and UTC time. |
| `GET` | `/events` | Returns the recent in-memory event buffer. |
| `POST` | `/ingest` | Scores one event payload and stores it in the recent event buffer. |

The `POST /ingest` request body follows `schema.json`:

```json
{
  "event_id": "string",
  "timestamp": "string",
  "scenario_id": "string",
  "source": "string",
  "label": "string",
  "features": {}
}
```

The response includes prediction fields such as `pred_is_attack`, `risk_score`, `recon_mse`, `recon_threshold`, `ocsvm_outlier`, and `ocsvm_score`.

## Replay

Replay labelled traffic to the API:

```bash
python red_replay.py --csv "Monday-WorkingHours.pcap_ISCX.csv" --label BENIGN --scenario-id benign --nrows 2000 --rate 80
python red_replay.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" --label DDoS --scenario-id ddos --nrows 2000 --rate 80
python red_replay.py --csv "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv" --label PortScan --scenario-id portscan --nrows 2000 --rate 80
```

Replay options include:

- `--csv`
- `--blue-url`
- `--scenario-id`
- `--nrows`
- `--label`
- `--rate`
- `--print-every`
- `--synthetic`
- `--synthetic-label`
- `--noise-std`
- `--spike-prob`
- `--spike-scale`
- `--seed`

## Dashboard

Start the dashboard from the `dashboard/` directory:

```bash
python -m http.server 8080
```

Open:

```text
http://127.0.0.1:8080
```

The dashboard polls `http://127.0.0.1:8000/events`, updates summary counters, renders a recent intrusion log, and plots reconstruction error with Chart.js.

## Windows Demo Script

On Windows, `start_demo.bat` launches the API, dashboard server, and replay streams in separate terminals:

```bat
start_demo.bat
```

The script uses `.\.venv_local\Scripts\python.exe` when available and falls back to `python`.

## Notebooks

The repository includes notebook files for exploratory IDS workflows:

- `autoencoder1.ipynb`
- `hybrid_ids_pipeline.ipynb`
- `svm2.ipynb`
- `svm3.ipynb`

`create_notebook.py` writes `hybrid_ids_pipeline.ipynb` in the repository root.

## Contributing

Keep changes aligned with the existing command-line entry points and event schema. For code changes, run syntax validation on the Python entry points:

```bash
python -m compileall app.py inference.py blue_server.py red_replay.py run_hybrid_test.py create_notebook.py
```

For behavior changes, run the relevant training, evaluation, API, replay, or dashboard command shown above.
