> Project note: This guide runs the full local Blue Team + Red Team demonstration for the hybrid IDS pipeline.

## Two-team demo (same machine)

### 0) Install deps

```bash
python -m pip install -r requirements.txt
```

### 1) Train artifacts (one-time)

This creates `artifacts/` with `autoencoder.keras`, `ocsvm.joblib`, `scaler.joblib`, `meta.json`.

```bash
python app.py train --data-dir . --out-dir artifacts --rows-per-file 20000 --epochs 10 --holdout-attack-labels "DDoS,PortScan"
```

### 2) Blue Team (Terminal 1)

```bash
python blue_server.py --model-dir artifacts --host 127.0.0.1 --port 8000
```

Health check: open `http://127.0.0.1:8000/health`

### 3) Red Team (Terminal 2)

Replay benign then attack.

```bash
python red_replay.py --csv "Monday-WorkingHours.pcap_ISCX.csv" --label BENIGN --scenario-id benign --nrows 2000 --rate 80
python red_replay.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" --label DDoS --scenario-id ddos --nrows 2000 --rate 80
python red_replay.py --csv "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv" --label PortScan --scenario-id portscan --nrows 2000 --rate 80
```

### Notes
- Use `--rate` to speed up/slow down the live stream.
- If the Blue server fails to start, ensure `artifacts/meta.json` exists (train step done).

