"""Configuration management for the IADPS framework."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BASE_DIR / "app"
MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"
DB_PATH = Path(os.environ.get("IADPS_DB_PATH", str(BASE_DIR / "iadps.db")))


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (MODELS_DIR, DATASETS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class SchedulerConfig:
    """Dynamic priority, aging, fairness, and interface-aware scheduler parameters."""

    # Dynamic priority weights (normalized contribution before aging)
    w_ml_priority: float = 0.30
    w_deadline_urgency: float = 0.35
    w_latency_sensitivity: float = 0.20
    w_service_class: float = 0.15

    # Priority aging & starvation protection
    aging_rate_per_sec: float = 4.5
    max_aging_boost: float = 45.0
    max_wait_threshold_sec: float = 12.0
    starvation_boost: float = 35.0
    deadline_critical_guard_ms: float = 250.0

    # Interface-aware & resource parameters
    assumed_pcie_bandwidth_mb_s: float = 12000.0  # Conservative PCIe Gen4 x16 effective host-device estimate when unmeasured
    gpu_launch_overhead_ms: float = 0.8
    gpu_memory_safety_margin_mb: float = 512.0
    gpu_utilization_soft_cap: float = 92.0
    cpu_utilization_soft_cap: float = 90.0
    max_concurrent_cpu_tasks: int = 4
    max_concurrent_gpu_tasks: int = 2
    scheduler_tick_interval_sec: float = 0.25

    # Fairness & baseline parameters
    fairness_penalty_weight: float = 0.15
    rr_quantum_ms: float = 50.0

    # Category weights for weighted resource sharing
    category_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "ai_inference": 1.2,
            "ai_training": 1.0,
            "matrix_compute": 1.0,
            "background_analytics": 0.8,
            "cpu_bound_control": 1.0,
        }
    )

    def to_dict(self) -> Dict[str, object]:
        """Serialize scheduler config to a dictionary."""
        return {
            "w_ml_priority": self.w_ml_priority,
            "w_deadline_urgency": self.w_deadline_urgency,
            "w_latency_sensitivity": self.w_latency_sensitivity,
            "w_service_class": self.w_service_class,
            "aging_rate_per_sec": self.aging_rate_per_sec,
            "max_aging_boost": self.max_aging_boost,
            "max_wait_threshold_sec": self.max_wait_threshold_sec,
            "starvation_boost": self.starvation_boost,
            "deadline_critical_guard_ms": self.deadline_critical_guard_ms,
            "assumed_pcie_bandwidth_mb_s": self.assumed_pcie_bandwidth_mb_s,
            "gpu_launch_overhead_ms": self.gpu_launch_overhead_ms,
            "gpu_memory_safety_margin_mb": self.gpu_memory_safety_margin_mb,
            "gpu_utilization_soft_cap": self.gpu_utilization_soft_cap,
            "cpu_utilization_soft_cap": self.cpu_utilization_soft_cap,
            "max_concurrent_cpu_tasks": self.max_concurrent_cpu_tasks,
            "max_concurrent_gpu_tasks": self.max_concurrent_gpu_tasks,
            "scheduler_tick_interval_sec": self.scheduler_tick_interval_sec,
            "fairness_penalty_weight": self.fairness_penalty_weight,
            "rr_quantum_ms": self.rr_quantum_ms,
            "category_weights": dict(self.category_weights),
        }
