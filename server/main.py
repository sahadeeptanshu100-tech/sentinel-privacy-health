"""
Sentinel aggregation server.

Design rule for this file: assume it will be compromised. Everything here is
written so that an attacker with full read access to the process and the
database learns nothing about any individual.

Concretely, the server never receives and cannot derive:
  * raw health logs, or any normalised version of them
  * per-user anomaly scores or thresholds
  * device identifiers that persist across rounds
  * coordinates finer than a zone the operator configured in advance

What it does receive: FP16 weight deltas that were clipped and noised on the
device, and one randomised bit per device per day for the public map.

Run:
    uvicorn server.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.model import ConvAutoencoder, get_flat  # noqa: E402
from ml.server import FedAvgServer, SignalAggregator  # noqa: E402

# --- configuration ---------------------------------------------------------
MIN_CLIENTS_PER_ROUND = int(os.getenv("SENTINEL_MIN_CLIENTS", "3"))
ROUND_TIMEOUT_S = float(os.getenv("SENTINEL_ROUND_TIMEOUT", "60"))
CLIP_NORM = float(os.getenv("SENTINEL_CLIP_NORM", "0.5"))
SIGNAL_EPSILON = float(os.getenv("SENTINEL_SIGNAL_EPS", "2.0"))
MIN_REPORTS_PER_ZONE = int(os.getenv("SENTINEL_MIN_REPORTS", "25"))
ZONES = json.loads(os.getenv("SENTINEL_ZONES", "null")) or {
    # zone id -> display centroid. Deliberately coarse: these are the *only*
    # geographies the system can represent, so no finer location can leak.
    "ZONE-00": {"name": "North Campus", "lat": 22.5958, "lng": 88.4120},
    "ZONE-01": {"name": "Central Halls", "lat": 22.5726, "lng": 88.3639},
    "ZONE-02": {"name": "Riverside", "lat": 22.5550, "lng": 88.3300},
    "ZONE-03": {"name": "East Blocks", "lat": 22.5850, "lng": 88.4300},
    "ZONE-04": {"name": "South Quarter", "lat": 22.5300, "lng": 88.3500},
    "ZONE-05": {"name": "West Gate", "lat": 22.5700, "lng": 88.3200},
}


class RoundState:
    """One federated round. Deltas are held in memory only for as long as the
    round takes to aggregate, then dropped -- there is no code path that writes
    an individual update to disk."""

    def __init__(self, index: int):
        self.index = index
        self.opened_at = time.time()
        self.deltas: list[tuple[np.ndarray, int]] = []
        self.lock = asyncio.Lock()

    @property
    def n(self) -> int:
        return len(self.deltas)


@dataclass
class Hub:
    fed: FedAvgServer = None
    signals: SignalAggregator = None
    round: RoundState = None
    round_index: int = 0
    connected: int = 0
    latest_zone_estimates: dict = field(default_factory=dict)
    daily_reports: list = field(default_factory=list)
    round_log: list = field(default_factory=list)

    def start_round(self) -> RoundState:
        self.round_index += 1
        self.round = RoundState(self.round_index)
        return self.round


hub = Hub()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = ConvAutoencoder()
    hub.fed = FedAvgServer(get_flat(model))
    hub.signals = SignalAggregator(epsilon=SIGNAL_EPSILON, min_reports=MIN_REPORTS_PER_ZONE)
    hub.start_round()
    yield


app = FastAPI(title="Sentinel Aggregator", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only; pin to the PWA origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Model path
# ---------------------------------------------------------------------------

@app.get("/api/model/global")
def global_model():
    """Broadcast W_t as FP16. Public by design -- the global model is not
    sensitive, and making it fetchable lets anyone audit what clients run."""
    w = hub.fed.global_flat.astype(np.float16)
    return {
        "round": hub.round_index,
        "n_params": int(w.size),
        "dtype": "float16",
        "clip_norm": CLIP_NORM,
        "weights": w.tobytes().hex(),
    }


class UpdateIn(BaseModel):
    weights_hex: str = Field(..., description="FP16 delta, hex-encoded")
    n_examples: int = Field(..., ge=1, le=100_000)
    round: int


@app.post("/api/model/update")
async def submit_update(u: UpdateIn):
    """Accept one client's noised delta.

    The server re-clips on arrival. It cannot verify that a client added its DP
    noise honestly -- that is what secure aggregation would provide -- but it
    can bound the damage one client does to the average, which is the difference
    between a bad-faith client degrading the model and destroying it.
    """
    if u.round != hub.round_index:
        raise HTTPException(409, f"stale round {u.round}; current is {hub.round_index}")
    try:
        delta = np.frombuffer(bytes.fromhex(u.weights_hex), dtype=np.float16).astype(np.float32)
    except ValueError:
        raise HTTPException(400, "weights_hex is not valid hex")
    if delta.size != hub.fed.global_flat.size:
        raise HTTPException(400, f"expected {hub.fed.global_flat.size} params, got {delta.size}")
    if not np.all(np.isfinite(delta)):
        raise HTTPException(400, "update contains non-finite values")

    norm = float(np.linalg.norm(delta))
    # server-side clipping: a client cannot exceed the sensitivity bound the
    # noise was calibrated against, whether by malice or by a client-side bug
    if norm > CLIP_NORM * 1.05:
        delta = delta * (CLIP_NORM / norm)

    async with hub.round.lock:
        hub.round.deltas.append((delta, u.n_examples))
        n = hub.round.n
    return {"accepted": True, "round": hub.round_index, "received": n,
            "needed": MIN_CLIENTS_PER_ROUND}


@app.post("/api/model/close_round")
async def close_round():
    """Aggregate and advance. In production this is driven by a scheduler, not
    an endpoint; it is exposed here so the demo can step rounds on demand."""
    async with hub.round.lock:
        if hub.round.n < MIN_CLIENTS_PER_ROUND:
            raise HTTPException(
                425,
                f"only {hub.round.n} of {MIN_CLIENTS_PER_ROUND} required updates; "
                "aggregating fewer would weaken the anonymity set",
            )
        deltas = hub.round.deltas
        idx = hub.round.index

    n = np.array([d[1] for d in deltas], dtype=np.float64)
    w = n / n.sum()
    agg = (w[:, None] * np.stack([d[0] for d in deltas])).sum(0)
    hub.fed.global_flat = (hub.fed.global_flat + agg).astype(np.float32)

    entry = {
        "round": idx,
        "n_clients": len(deltas),
        "total_examples": int(n.sum()),
        "uplink_kb": round(len(deltas) * hub.fed.global_flat.size * 2 / 1024, 2),
        "closed_at": time.time(),
    }
    hub.round_log.append(entry)
    hub.start_round()  # deltas go out of scope here and are never persisted
    return {"aggregated": entry, "new_round": hub.round_index}


# ---------------------------------------------------------------------------
# Signal path -- the public map
# ---------------------------------------------------------------------------

class SignalIn(BaseModel):
    zone: str
    bit: bool = Field(..., description="ALREADY randomised on the device")
    epsilon: float = Field(SIGNAL_EPSILON, description="budget the client used")


@app.post("/api/signal/report")
def report_signal(s: SignalIn):
    if s.zone not in ZONES:
        raise HTTPException(400, f"unknown zone {s.zone}")
    if abs(s.epsilon - SIGNAL_EPSILON) > 1e-9:
        # a client using a different budget would break the debiasing estimator
        raise HTTPException(400, f"server signal budget is eps={SIGNAL_EPSILON}")
    hub.daily_reports.append((s.zone, bool(s.bit)))
    return {"accepted": True, "note": "bit is plausibly deniable; no identifier stored"}


@app.post("/api/signal/aggregate")
def aggregate_signals():
    est = hub.signals.ingest(hub.daily_reports)
    hub.signals.update_baseline()
    hub.latest_zone_estimates = est
    hub.daily_reports = []
    return {"zones": len(est)}


@app.get("/api/map")
def map_view():
    """What the dashboard renders. Zones below the reporting floor are returned
    as suppressed rather than omitted, so the map shows *where it cannot speak*
    instead of silently implying zero risk."""
    out = []
    for zid, meta in ZONES.items():
        e = hub.latest_zone_estimates.get(zid)
        if e is None:
            out.append({"zone": zid, **meta, "risk": "insufficient-data",
                        "rate": None, "n_reports": 0, "suppressed": True})
            continue
        out.append({
            "zone": zid, **meta,
            "risk": e.risk_level,
            "rate": None if e.suppressed else round(e.estimated_rate, 4),
            "stderr": None if e.suppressed else round(e.stderr, 4),
            "z_score": None if e.suppressed else round(e.z_score, 2),
            "n_reports": e.n_reports,
            "suppressed": e.suppressed,
        })
    return {
        "generated_at": time.time(),
        "signal_epsilon": SIGNAL_EPSILON,
        "min_reports_per_zone": MIN_REPORTS_PER_ZONE,
        "zones": out,
    }


@app.get("/api/status")
def status():
    return {
        "round": hub.round_index,
        "updates_this_round": hub.round.n if hub.round else 0,
        "min_clients_per_round": MIN_CLIENTS_PER_ROUND,
        "connected_clients": hub.connected,
        "n_params": int(hub.fed.global_flat.size),
        "clip_norm": CLIP_NORM,
        "signal_epsilon": SIGNAL_EPSILON,
        "rounds_completed": len(hub.round_log),
        "pending_signal_reports": len(hub.daily_reports),
        "privacy_note": (
            "No raw health data, per-user score, or persistent device id is "
            "accepted by any endpoint on this server."
        ),
    }


# ---------------------------------------------------------------------------
# WebSocket: round coordination
# ---------------------------------------------------------------------------

@app.websocket("/ws")
async def ws(sock: WebSocket):
    """Coordination channel. Carries round announcements and weight payloads.

    The connection is deliberately anonymous: the server assigns an ephemeral
    id that lives only for the socket's lifetime and is never written anywhere,
    so updates cannot be linked across rounds.
    """
    await sock.accept()
    hub.connected += 1
    ephemeral = secrets.token_hex(8)
    try:
        await sock.send_json({
            "type": "welcome",
            "ephemeral_id": ephemeral,
            "round": hub.round_index,
            "n_params": int(hub.fed.global_flat.size),
            "clip_norm": CLIP_NORM,
            "signal_epsilon": SIGNAL_EPSILON,
        })
        while True:
            msg = await sock.receive_json()
            kind = msg.get("type")

            if kind == "request_model":
                w = hub.fed.global_flat.astype(np.float16)
                await sock.send_json({
                    "type": "model",
                    "round": hub.round_index,
                    "dtype": "float16",
                    "weights": w.tobytes().hex(),
                })

            elif kind == "submit_update":
                try:
                    r = await submit_update(UpdateIn(
                        weights_hex=msg["weights_hex"],
                        n_examples=int(msg["n_examples"]),
                        round=int(msg["round"]),
                    ))
                    await sock.send_json({"type": "ack", **r})
                except HTTPException as e:
                    await sock.send_json({"type": "error", "detail": e.detail,
                                          "status": e.status_code})

            elif kind == "submit_signal":
                hub.daily_reports.append((msg["zone"], bool(msg["bit"])))
                await sock.send_json({"type": "ack_signal"})

            elif kind == "ping":
                await sock.send_json({"type": "pong", "round": hub.round_index})

            else:
                await sock.send_json({"type": "error",
                                      "detail": f"unknown message type {kind!r}"})
    except WebSocketDisconnect:
        pass
    finally:
        hub.connected = max(0, hub.connected - 1)


# serve the PWA if it has been built next to the server
_web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
if os.path.isdir(_web):
    app.mount("/", StaticFiles(directory=_web, html=True), name="web")


@app.exception_handler(404)
def not_found(_, __):
    return JSONResponse({"detail": "no such endpoint"}, status_code=404)
