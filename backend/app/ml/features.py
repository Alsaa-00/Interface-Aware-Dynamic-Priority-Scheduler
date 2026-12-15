"""Feature engineering and ground-truth label definitions for IADPS ML models."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.core.schemas import ServiceClass, TaskRecord, WorkloadType

WORKLOAD_TYPE_MAP: Dict[str, int] = {
    WorkloadType.AI_INFERENCE.value: 0,
    WorkloadType.AI_TRAINING.value: 1,
    WorkloadType.MATRIX_COMPUTE.value: 2,
    WorkloadType.BACKGROUND_ANALYTICS.value: 3,
    WorkloadType.CPU_BOUND_CONTROL.value: 4,
}

SERVICE_CLASS_MAP: Dict[str, int] = {
    ServiceClass.REALTIME.value: 3,
    ServiceClass.INTERACTIVE.value: 2,
    ServiceClass.BATCH.value: 1,
    ServiceClass.BACKGROUND.value: 0,
}

FEATURE_COLUMNS: List[str] = [
    "workload_type_enc",
    "service_class_enc",
    "input_size",
    "batch_size",
    "iterations",
    "memory_mb",
    "data_transfer_mb",
    "compute_intensity",
    "deadline_ms",
    "target_latency_ms",
    "gpu_compatible_int",
    "cpu_utilization_pct",
    "gpu_utilization_pct",
    "gpu_free_memory_mb",
    "cpu_queue_depth",
    "gpu_queue_depth",
]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "workload_type_enc": "Workload Type",
    "service_class_enc": "Service Class",
    "input_size": "Input Dimension",
    "batch_size": "Batch Size",
    "iterations": "Iterations",
    "memory_mb": "Memory Footprint (MB)",
    "data_transfer_mb": "PCIe Transfer Volume (MB)",
    "compute_intensity": "Compute Intensity",
    "deadline_ms": "Deadline (ms)",
    "target_latency_ms": "Target Latency (ms)",
    "gpu_compatible_int": "GPU Compatibility",
    "cpu_utilization_pct": "CPU Utilization (%)",
    "gpu_utilization_pct": "GPU Utilization (%)",
    "gpu_free_memory_mb": "GPU Free VRAM (MB)",
    "cpu_queue_depth": "CPU Queue Depth",
    "gpu_queue_depth": "GPU Queue Depth",
}


def task_to_feature_dict(
    task: TaskRecord, resource_snapshot: Dict[str, Any]
) -> Dict[str, float]:
    """Convert a TaskRecord and ResourceManager snapshot into model input features."""
    summary = resource_snapshot.get("summary", {})
    sched_load = resource_snapshot.get("scheduler_load", {})

    return {
        "workload_type_enc": float(WORKLOAD_TYPE_MAP.get(task.workload_type.value, 0)),
        "service_class_enc": float(SERVICE_CLASS_MAP.get(task.service_class.value, 1)),
        "input_size": float(task.input_size),
        "batch_size": float(task.batch_size),
        "iterations": float(task.iterations),
        "memory_mb": float(task.memory_mb),
        "data_transfer_mb": float(task.data_transfer_mb),
        "compute_intensity": float(task.compute_intensity),
        "deadline_ms": float(task.deadline_ms),
        "target_latency_ms": float(task.target_latency_ms),
        "gpu_compatible_int": 1.0 if task.gpu_compatible else 0.0,
        "cpu_utilization_pct": float(summary.get("cpu_utilization_pct") or 0.0),
        "gpu_utilization_pct": float(summary.get("gpu_utilization_pct") or 0.0),
        "gpu_free_memory_mb": float(summary.get("gpu_memory_free_mb") or 0.0),
        "cpu_queue_depth": float(sched_load.get("cpu_active_tasks") or 0),
        "gpu_queue_depth": float(sched_load.get("gpu_active_tasks") or 0),
    }


def dataframe_from_feature_dicts(rows: List[Dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[FEATURE_COLUMNS].astype(np.float64)


def derive_priority_label(
    deadline_ms: float,
    target_latency_ms: float,
    service_class: str,
    best_exec_ms: float,
) -> str:
    """Derive objective priority class from deadline tightness and service target."""
    slack_ratio = (deadline_ms - best_exec_ms) / max(deadline_ms, 1.0)
    if service_class == ServiceClass.REALTIME.value or deadline_ms <= 150.0 or slack_ratio < 0.45:
        return "High"
    if (
        service_class == ServiceClass.INTERACTIVE.value
        or target_latency_ms <= 300.0
        or slack_ratio < 0.75
    ):
        return "Medium"
    return "Low"


def derive_latency_sensitivity(
    deadline_ms: float,
    target_latency_ms: float,
    service_class: str,
    workload_type: str,
) -> int:
    """Derive latency sensitivity (1 = Sensitive, 0 = Non-sensitive) from service targets."""
    if service_class in (ServiceClass.REALTIME.value, ServiceClass.INTERACTIVE.value):
        if target_latency_ms <= 250.0 or deadline_ms <= 450.0:
            return 1
    if workload_type == WorkloadType.AI_INFERENCE.value and deadline_ms <= 300.0:
        return 1
    if target_latency_ms <= 120.0:
        return 1
    return 0
