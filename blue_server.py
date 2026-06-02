"""Blue Team API service.

The service has two roles in the demo:
- receive streamed feature events from the replay client
- expose enriched prediction results to the browser dashboard

It intentionally keeps state in memory (`recent_events`) because the goal is a simple
local demo, not durable event storage.
"""
import argparse
import datetime as dt
from typing import Any, Dict, Optional
from collections import deque

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import Detector


class EventIn(BaseModel):
    # A minimal event envelope. Most IDS-specific content lives inside `features` so the
    # schema can stay stable even if the feature set evolves with retraining.
    event_id: str
    timestamp: str
    scenario_id: Optional[str] = None
    source: Optional[str] = None
    label: Optional[str] = None
    features: Dict[str, Any] = Field(default_factory=dict)


def create_app(model_dir: str) -> FastAPI:
    # The detector is created once at startup so model loading does not happen on every
    # request. FastAPI handlers then reuse that in-memory instance.
    detector = Detector(model_dir=model_dir)
    app = FastAPI(title="CyberSentinel Blue Team API", version="1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Keep only the most recent events needed by the dashboard. A bounded deque avoids
    # unbounded memory growth during long-running demos.
    recent_events = deque(maxlen=5000)

    @app.get("/health")
    def health():
        # Lightweight readiness probe for scripts or manual checks.
        return {"status": "ok", "time": dt.datetime.utcnow().isoformat() + "Z"}

    @app.get("/events")
    def get_events():
        # Dashboard polling endpoint. Returns the full recent buffer; the browser is
        # responsible for deduplicating event IDs client-side.
        return {"events": list(recent_events)}

    @app.post("/ingest")
    def ingest(event: EventIn):
        # Core online scoring path: take one event, run detection, attach metadata,
        # append it to the in-memory feed, and return the scored record immediately.
        result = detector.predict(event.features)
        # Optional online scoring if label is provided. In live production traffic this
        # is usually unknown, but replayed labelled datasets can include ground truth.
        y_true_attack = None
        if event.label is not None:
            y_true_attack = 1 if str(event.label) != detector.benign_label else 0
        response_data = {
            "timestamp": event.timestamp,
            "event_id": event.event_id,
            "scenario_id": event.scenario_id,
            "pred_is_attack": result.is_attack,
            "risk_score": result.risk_score,
            "recon_mse": result.recon_mse,
            "recon_threshold": detector.recon_threshold,
            "ocsvm_outlier": result.ocsvm_outlier,
            "ocsvm_score": result.ocsvm_score,
            "true_is_attack": y_true_attack,
            "features": event.features,
        }
        recent_events.append(response_data)
        return response_data

    return app


def main() -> None:
    # CLI wrapper so the API can be launched directly without an external ASGI command.
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts", help="Directory with autoencoder.keras, ocsvm.joblib, scaler.joblib, meta.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    import uvicorn

    uvicorn.run(create_app(args.model_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

