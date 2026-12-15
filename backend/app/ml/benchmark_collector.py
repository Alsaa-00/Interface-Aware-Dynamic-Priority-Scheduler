"""Real hardware benchmark collector to build measured ML training datasets."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from app.core.config import DATASETS_DIR, ensure_directories
from app.core.schemas import DeviceType, ServiceClass, TaskSubmitRequest, WorkloadType
from app.execution.real_executor import RealTaskExecutor
from app.ml.features import (
    WORKLOAD_TYPE_MAP,
    SERVICE_CLASS_MAP,
    derive_latency_sensitivity,
    derive_priority_label,
)
from app.resources.resource_manager import ResourceManager
from app.workload.characterizer import WorkloadCharacterizer

logger = logging.getLogger(__name__)

DATASET_PATH = DATASETS_DIR / "measured_workload_dataset.csv"


def collect_measured_dataset(
    samples: int = 120,
    seed: int = 42,
    output_path: Path = DATASET_PATH,
) -> Dict[str, Any]:
    """Execute real CPU and (if available) CUDA workloads to collect true timing data."""
    ensure_directories()
    rng = random.Random(seed)
    characterizer = WorkloadCharacterizer()
    executor = RealTaskExecutor()
    resources = ResourceManager()

    cuda_available = executor.cuda_ready()
    logger.info("Starting real hardware benchmark collection (cuda_available=%s, samples=%d)", cuda_available, samples)

    # Warm up PyTorch & CUDA kernels (including autograd) so one-time JIT doesn't skew initial samples
    for w_type in (WorkloadType.MATRIX_COMPUTE, WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE):
        warmup_req = TaskSubmitRequest(
            name=f"warmup-{w_type.value}",
            workload_type=w_type,
            input_size=256,
            batch_size=8,
            iterations=1,
        )
        warmup_task = characterizer.characterize(warmup_req)
        executor.execute(warmup_task, DeviceType.CPU)
        if cuda_available:
            executor.execute(warmup_task, DeviceType.GPU)

    workload_grid = [
        WorkloadType.AI_INFERENCE,
        WorkloadType.AI_TRAINING,
        WorkloadType.MATRIX_COMPUTE,
        WorkloadType.BACKGROUND_ANALYTICS,
        WorkloadType.CPU_BOUND_CONTROL,
    ]
    input_sizes = [128, 256, 512, 1024, 1536, 2048]
    batch_sizes = [4, 16, 32, 64, 128, 256]

    rows: List[Dict[str, Any]] = []
    for i in range(samples):
        wtype = workload_grid[i % len(workload_grid)]
        input_size = rng.choice(input_sizes)
        batch_size = rng.choice(batch_sizes)
        iterations = rng.choice([1, 2, 4, 6, 10])

        if wtype == WorkloadType.AI_INFERENCE:
            service_class = rng.choice([ServiceClass.REALTIME, ServiceClass.INTERACTIVE])
            deadline_ms = rng.uniform(50.0, 400.0)
        elif wtype == WorkloadType.AI_TRAINING:
            service_class = rng.choice([ServiceClass.INTERACTIVE, ServiceClass.BATCH])
            deadline_ms = rng.uniform(250.0, 1800.0)
        elif wtype == WorkloadType.MATRIX_COMPUTE:
            service_class = rng.choice([ServiceClass.REALTIME, ServiceClass.INTERACTIVE, ServiceClass.BATCH])
            deadline_ms = rng.uniform(80.0, 900.0)
        elif wtype == WorkloadType.BACKGROUND_ANALYTICS:
            service_class = rng.choice([ServiceClass.BATCH, ServiceClass.BACKGROUND])
            deadline_ms = rng.uniform(600.0, 4000.0)
        else:
            service_class = rng.choice([ServiceClass.INTERACTIVE, ServiceClass.BACKGROUND])
            deadline_ms = rng.uniform(150.0, 1200.0)

        req = TaskSubmitRequest(
            name=f"bench-{i:03d}",
            workload_type=wtype,
            input_size=input_size,
            batch_size=batch_size,
            deadline_ms=round(deadline_ms, 2),
            service_class=service_class,
            iterations=iterations,
        )
        task = characterizer.characterize(req)
        snap = resources.get_snapshot()
        summary = snap["summary"]

        cpu_res = executor.execute(task, DeviceType.CPU)
        actual_cpu_ms = float(cpu_res["total_time_ms"])

        actual_gpu_ms = None
        actual_h2d_ms = None
        if cuda_available and task.gpu_compatible:
            gpu_res = executor.execute(task, DeviceType.GPU)
            actual_gpu_ms = float(gpu_res["total_time_ms"])
            actual_h2d_ms = float(gpu_res["h2d_time_ms"])

        best_exec = min(actual_cpu_ms, actual_gpu_ms) if actual_gpu_ms is not None else actual_cpu_ms
        priority_label = derive_priority_label(
            deadline_ms=task.deadline_ms,
            target_latency_ms=task.target_latency_ms,
            service_class=task.service_class.value,
            best_exec_ms=best_exec,
        )
        latency_sens = derive_latency_sensitivity(
            deadline_ms=task.deadline_ms,
            target_latency_ms=task.target_latency_ms,
            service_class=task.service_class.value,
            workload_type=task.workload_type.value,
        )

        rows.append(
            {
                "task_id": task.task_id,
                "workload_type": task.workload_type.value,
                "service_class": task.service_class.value,
                "workload_type_enc": WORKLOAD_TYPE_MAP[task.workload_type.value],
                "service_class_enc": SERVICE_CLASS_MAP[task.service_class.value],
                "input_size": task.input_size,
                "batch_size": task.batch_size,
                "iterations": task.iterations,
                "memory_mb": task.memory_mb,
                "data_transfer_mb": task.data_transfer_mb,
                "compute_intensity": task.compute_intensity,
                "deadline_ms": task.deadline_ms,
                "target_latency_ms": task.target_latency_ms,
                "gpu_compatible_int": 1 if task.gpu_compatible else 0,
                "cpu_utilization_pct": summary.get("cpu_utilization_pct") or 0.0,
                "gpu_utilization_pct": summary.get("gpu_utilization_pct") or 0.0,
                "gpu_free_memory_mb": summary.get("gpu_memory_free_mb") or 0.0,
                "cpu_queue_depth": 0,
                "gpu_queue_depth": 0,
                "actual_cpu_time_ms": round(actual_cpu_ms, 4),
                "actual_gpu_time_ms": round(actual_gpu_ms, 4) if actual_gpu_ms is not None else None,
                "actual_h2d_time_ms": round(actual_h2d_ms, 4) if actual_h2d_ms is not None else None,
                "priority_class": priority_label,
                "latency_sensitive": latency_sens,
                "measurement_source": "real_hardware",
                "cuda_verified": cuda_available and task.gpu_compatible,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return {
        "dataset_path": str(output_path),
        "samples_collected": len(df),
        "cuda_samples": int(df["actual_gpu_time_ms"].notna().sum()),
        "cuda_available": cuda_available,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = collect_measured_dataset()
    print(res)
