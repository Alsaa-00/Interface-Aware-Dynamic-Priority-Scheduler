"""Rolling runtime telemetry collector for live dashboard charts."""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List


class TelemetryCollector:
    """Thread-safe circular buffer storing live system utilization samples."""

    def __init__(self, max_points: int = 120) -> None:
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_points)
        self._lock = threading.Lock()

    def record(
        self,
        resource_snapshot: Dict[str, Any],
        task_counts: Dict[str, int],
        avg_latency_ms: float,
        throughput_tps: float,
    ) -> Dict[str, Any]:
        summary = resource_snapshot["summary"]
        point = {
            "timestamp": time.time(),
            "time_label": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "cpu_utilization_pct": summary.get("cpu_utilization_pct", 0.0),
            "ram_utilization_pct": summary.get("ram_utilization_pct", 0.0),
            "gpu_utilization_pct": summary.get("gpu_utilization_pct"),
            "gpu_memory_used_mb": summary.get("gpu_memory_used_mb"),
            "gpu_memory_total_mb": summary.get("gpu_memory_total_mb"),
            "gpu_temperature_c": summary.get("gpu_temperature_c"),
            "queued": task_counts.get("QUEUED", 0),
            "running": task_counts.get("RUNNING", 0),
            "completed": task_counts.get("COMPLETED", 0),
            "failed": task_counts.get("FAILED", 0),
            "avg_latency_ms": round(avg_latency_ms, 2),
            "throughput_tps": round(throughput_tps, 3),
        }
        with self._lock:
            self._buffer.append(point)
        return point

    def history(self, limit: int = 60) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
        return items[-limit:]
