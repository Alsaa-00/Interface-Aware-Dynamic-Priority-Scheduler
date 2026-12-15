"""Unified CPU and GPU resource state manager for scheduling decisions."""

from __future__ import annotations

from typing import Any, Dict, List

from app.resources.cpu_monitor import CPUMonitor
from app.resources.gpu_monitor import GPUMonitor


class ResourceManager:
    """Aggregates live hardware telemetry and scheduler queue contention state."""

    def __init__(self) -> None:
        self.cpu_monitor = CPUMonitor()
        self.gpu_monitor = GPUMonitor()

    def get_snapshot(
        self,
        cpu_active_tasks: int = 0,
        gpu_active_tasks: int = 0,
        queued_tasks: int = 0,
        active_gpu_task_ids: List[str] | None = None,
    ) -> Dict[str, Any]:
        cpu_state = self.cpu_monitor.get_cpu_status()
        gpu_state = self.gpu_monitor.get_gpu_status()

        primary = gpu_state.get("primary_gpu") or {}
        return {
            "cpu": cpu_state,
            "gpu": gpu_state,
            "scheduler_load": {
                "cpu_active_tasks": cpu_active_tasks,
                "gpu_active_tasks": gpu_active_tasks,
                "queued_tasks": queued_tasks,
                "active_gpu_task_ids": active_gpu_task_ids or [],
            },
            "summary": {
                "cpu_utilization_pct": cpu_state["cpu_utilization_pct"],
                "ram_utilization_pct": cpu_state["ram_utilization_pct"],
                "cuda_available": gpu_state["cuda_available"],
                "gpu_detected": gpu_state["gpu_detected"],
                "gpu_name": primary.get("name"),
                "gpu_utilization_pct": primary.get("gpu_utilization_pct"),
                "gpu_memory_used_mb": primary.get("used_memory_mb"),
                "gpu_memory_free_mb": primary.get("free_memory_mb"),
                "gpu_memory_total_mb": primary.get("total_memory_mb"),
                "gpu_temperature_c": primary.get("temperature_c"),
            },
        }
