"""Red Team replay client for the local IDS demo.

This script turns dataset rows into API events and sends them at a controlled rate to
the Blue Team server. It can replay real labelled traffic or inject synthetic feature
noise to mimic previously unseen anomalies.
"""
import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Optional
import math

import pandas as pd
import numpy as np
import requests

def sanitize_val(val):
    # The API expects JSON-serializable numeric values. Replace NaN/inf with 0.0 so
    # unusual dataset values do not break event serialization or model ingestion.
    try:
        fval = float(val)
        if math.isinf(fval) or math.isnan(fval):
            return 0.0
    except (ValueError, TypeError):
        pass
    return val

def now_iso() -> str:
    # Standardized UTC timestamp format used across the replay, API, and dashboard.
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_rows(csv_path: str, *, nrows: Optional[int], label_filter: Optional[str]) -> pd.DataFrame:
    # Replay is intentionally forgiving: it loads a single file, normalizes headers, and
    # optionally narrows rows to one attack/benign label for targeted demonstrations.
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    if "Label" not in df.columns:
        raise ValueError("CSV must have a 'Label' column.")
    if label_filter is not None:
        df = df[df["Label"].astype(str) == label_filter].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if nrows is not None:
        df = df.head(nrows)
    return df


def apply_synthetic_noise(
    df: pd.DataFrame,
    *,
    feature_cols: list[str],
    noise_std: float,
    spike_prob: float,
    spike_scale: float,
    seed: int,
) -> pd.DataFrame:
    """Create perturbed copies of real rows to simulate unfamiliar behavior.

    The generated rows still start from real traffic structure, but Gaussian noise and
    occasional spikes push feature values away from the original manifold. This is not a
    faithful adversary simulator; it is a simple way to pressure-test anomaly detection.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    values = out[feature_cols].to_numpy(dtype=np.float64, copy=True)

    # Gaussian perturbation plus occasional spikes creates attack-like synthetic anomalies.
    values += rng.normal(loc=0.0, scale=noise_std, size=values.shape)

    if spike_prob > 0.0 and spike_scale > 0.0:
        spike_mask = rng.random(size=values.shape) < spike_prob
        values += spike_mask * rng.normal(loc=0.0, scale=spike_scale, size=values.shape)

    out[feature_cols] = values
    return out


def main() -> None:
    # The CLI parameters are tuned for demo control: scenario naming, throttling, label
    # filtering, and optional synthetic anomaly generation.
    ap = argparse.ArgumentParser(description="Red Team dataset replay: stream CIC-IDS CSV rows to Blue localhost API.")
    ap.add_argument("--csv", required=True, help="Path to one CIC-IDS CSV file.")
    ap.add_argument("--blue-url", default="http://127.0.0.1:8000/ingest")
    ap.add_argument("--scenario-id", default="replay")
    ap.add_argument("--nrows", type=int, default=5000)
    ap.add_argument("--label", default=None, help="Optional Label filter, e.g. BENIGN or DDoS.")
    ap.add_argument("--rate", type=float, default=50.0, help="Events per second (approx).")
    ap.add_argument("--print-every", type=int, default=50)
    ap.add_argument("--synthetic", action="store_true", help="Add synthetic noise to feature values before replay.")
    ap.add_argument("--synthetic-label", default="SYNTHETIC", help="Label used for synthetic events.")
    ap.add_argument("--noise-std", type=float, default=1.0, help="Stddev of Gaussian synthetic noise.")
    ap.add_argument("--spike-prob", type=float, default=0.05, help="Per-feature probability of large synthetic spikes.")
    ap.add_argument("--spike-scale", type=float, default=6.0, help="Stddev for synthetic spike magnitude.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for synthetic noise.")
    args = ap.parse_args()

    df = load_rows(args.csv, nrows=args.nrows, label_filter=args.label)
    feature_cols = [c for c in df.columns if c != "Label"]

    if args.synthetic:
        df = apply_synthetic_noise(
            df,
            feature_cols=feature_cols,
            noise_std=args.noise_std,
            spike_prob=args.spike_prob,
            spike_scale=args.spike_scale,
            seed=args.seed,
        )
        df["Label"] = args.synthetic_label

    # Convert "events per second" into a sleep interval. The floor prevents division by
    # zero and also avoids accidental infinite-rate loops from bad input.
    delay = 1.0 / max(args.rate, 0.1)
    sent = 0
    for _, row in df.iterrows():
        # Each dataset row becomes one network event. We keep the original label only for
        # scoring/visualization; the detector itself uses feature values only.
        event = {
            "event_id": str(uuid.uuid4()),
            "timestamp": now_iso(),
            "scenario_id": args.scenario_id,
            "source": "red_replay",
            "label": str(row["Label"]),
            "features": {c: sanitize_val(row[c]) for c in feature_cols},
        }
        while True:
            try:
                r = requests.post(args.blue_url, json=event, timeout=10)
                r.raise_for_status()
                break
            except requests.exceptions.ConnectionError:
                # Helpful for startup races when the replay begins before the API is up.
                print(f"Server not ready, retrying in 2 seconds...")
                time.sleep(2)
            except Exception as e:
                # Any other error is logged and the loop moves on so a single bad event
                # does not crash the entire replay session.
                print(f"Error sending event: {e}")
                break

        sent += 1
        if sent % args.print_every == 0:
            try:
                # Progress output gives a concise operational picture while the replay is
                # running without flooding the terminal on every event.
                out = r.json()
                print(
                    f"sent={sent} label={event['label']} pred_attack={out.get('pred_is_attack')} "
                    f"risk={out.get('risk_score', 0):.2f} recon_mse={out.get('recon_mse', 0):.4f} "
                    f"oc_outlier={out.get('ocsvm_outlier')}"
                )
            except Exception:
                pass
        time.sleep(delay)

    print(f"Done. Sent {sent} events.")


if __name__ == "__main__":
    main()

