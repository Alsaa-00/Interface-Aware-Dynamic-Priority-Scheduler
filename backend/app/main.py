"""FastAPI application entry point with lifecycle management and live WebSocket updates."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import ensure_directories
from app.database.db import DatabaseManager
from app.evaluation.evaluator import ExperimentEvaluator
from app.ml.predictor import MLPredictionEngine
from app.monitoring.telemetry import TelemetryCollector
from app.resources.resource_manager import ResourceManager
from app.scheduler.engine import IADPSSchedulerService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("iadps.main")


class WebSocketHub:
    """Manages active WebSocket subscribers and thread-safe broadcasts."""

    def __init__(self) -> None:
        self.clients: Set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        if not self.clients:
            return
        payload = json.dumps(message)
        stale: list[WebSocket] = []
        for client in list(self.clients):
            try:
                await client.send_text(payload)
            except Exception:
                stale.append(client)
        for client in stale:
            self.clients.discard(client)

    def broadcast_from_thread(self, message: Dict[str, Any]) -> None:
        if self.loop is None or not self.clients:
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    hub = WebSocketHub()
    hub.loop = asyncio.get_running_loop()

    db = DatabaseManager()
    resource_manager = ResourceManager()
    ml_engine = MLPredictionEngine()
    telemetry = TelemetryCollector(max_points=180)
    scheduler = IADPSSchedulerService(
        db=db,
        resource_manager=resource_manager,
        ml_engine=ml_engine,
        telemetry=telemetry,
        on_update_callback=hub.broadcast_from_thread,
    )
    evaluator = ExperimentEvaluator(
        db=db,
        resource_manager=resource_manager,
        ml_engine=ml_engine,
    )

    app.state.hub = hub
    app.state.db = db
    app.state.resource_manager = resource_manager
    app.state.ml_engine = ml_engine
    app.state.telemetry = telemetry
    app.state.scheduler = scheduler
    app.state.evaluator = evaluator

    scheduler.start()

    async def periodic_ws_heartbeat() -> None:
        while True:
            await asyncio.sleep(1.5)
            if hub.clients:
                await hub.broadcast(
                    {
                        "type": "telemetry_tick",
                        "status": scheduler.get_status(),
                        "telemetry": telemetry.history(limit=40),
                    }
                )

    heartbeat_task = asyncio.create_task(periodic_ws_heartbeat())
    try:
        yield
    finally:
        heartbeat_task.cancel()
        scheduler.stop()


app = FastAPI(
    title="IADPS — Interface-Aware & Priority-Aware Dynamic Scheduling Framework",
    description=(
        "Research prototype backend for heterogeneous CPU-NVIDIA GPU dynamic scheduling, "
        "Random Forest execution-time & priority/latency prediction, priority aging, and "
        "comparative scheduling evaluation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    hub: WebSocketHub = app.state.hub
    scheduler: IADPSSchedulerService = app.state.scheduler
    telemetry: TelemetryCollector = app.state.telemetry
    await hub.connect(websocket)
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "initial_state",
                    "status": scheduler.get_status(),
                    "telemetry": telemetry.history(limit=40),
                }
            )
        )
        while True:
            # Keep socket alive; ignore client pings or echo acknowledgement
            _ = await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(websocket)
    except Exception:
        hub.disconnect(websocket)
