"""Automatic workload characterization module."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Dict

from app.core.schemas import (
    ServiceClass,
    TaskRecord,
    TaskStatus,
    TaskSubmitRequest,
    WorkloadType,
)


class WorkloadCharacterizer:
    """Evaluates workload parameters to compute resource footprint and compatibility."""

    # Approximate FLOPs multiplier per workload type (relative compute intensity)
    _INTENSITY_FACTOR: Dict[WorkloadType, float] = {
        WorkloadType.AI_INFERENCE: 1.4,
        WorkloadType.AI_TRAINING: 3.8,
        WorkloadType.MATRIX_COMPUTE: 2.0,
        WorkloadType.BACKGROUND_ANALYTICS: 0.9,
        WorkloadType.CPU_BOUND_CONTROL: 1.1,
    }

    _DEFAULT_TARGET_LATENCY_MS: Dict[ServiceClass, float] = {
        ServiceClass.REALTIME: 40.0,
        ServiceClass.INTERACTIVE: 150.0,
        ServiceClass.BATCH: 1200.0,
        ServiceClass.BACKGROUND: 4000.0,
    }

    def characterize(self, req: TaskSubmitRequest, arrival_time: float | None = None) -> TaskRecord:
        now = arrival_time if arrival_time is not None else time.time()
        arrival_iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
        task_id = f"TSK-{uuid.uuid4().hex[:8].upper()}"

        # Estimate tensor memory footprint (MB) from batch_size, input_size, and workload type
        # Float32 (4 bytes) matrices / activations + workspace factor
        if req.memory_mb is not None:
            memory_mb = float(req.memory_mb)
        else:
            bytes_per_elem = 4.0
            base_tensor_mb = (req.batch_size * req.input_size * req.input_size * bytes_per_elem) / (
                1024.0 * 1024.0
            )
            # Cap naive quadratic estimate for 1D feature dims while keeping scaling realistic
            activation_mb = (req.batch_size * req.input_size * 4.0) / (1024.0 * 1024.0)
            weight_mb = (req.input_size * req.input_size * 4.0) / (1024.0 * 1024.0)
            if req.workload_type == WorkloadType.AI_TRAINING:
                memory_mb = max(24.0, (activation_mb * 4.0 + weight_mb * 3.5))
            elif req.workload_type == WorkloadType.MATRIX_COMPUTE:
                memory_mb = max(16.0, base_tensor_mb * 0.15 + weight_mb * 2.5)
            elif req.workload_type == WorkloadType.AI_INFERENCE:
                memory_mb = max(16.0, activation_mb * 2.0 + weight_mb * 1.5)
            else:
                memory_mb = max(8.0, activation_mb * 1.5 + weight_mb * 0.5)
            memory_mb = round(min(memory_mb, 32768.0), 2)

        # Estimate PCIe Host-to-Device + Device-to-Host data transfer payload (MB)
        if req.data_transfer_mb is not None:
            data_transfer_mb = float(req.data_transfer_mb)
        else:
            input_payload_mb = (req.batch_size * req.input_size * 4.0) / (1024.0 * 1024.0)
            if req.workload_type == WorkloadType.AI_TRAINING:
                # Weights + batch tensors + gradient summary
                data_transfer_mb = round(max(2.0, input_payload_mb * 2.5 + 8.0), 3)
            elif req.workload_type == WorkloadType.MATRIX_COMPUTE:
                matrix_mb = (req.input_size * req.input_size * 4.0) / (1024.0 * 1024.0)
                data_transfer_mb = round(max(1.0, matrix_mb * 2.0), 3)
            elif req.workload_type == WorkloadType.AI_INFERENCE:
                data_transfer_mb = round(max(0.5, input_payload_mb * 1.5 + 1.0), 3)
            elif req.workload_type == WorkloadType.BACKGROUND_ANALYTICS:
                data_transfer_mb = round(max(1.0, input_payload_mb * 2.0), 3)
            else:
                data_transfer_mb = round(max(0.2, input_payload_mb), 3)

        # Compute intensity (GFLOP-equivalent proxy)
        factor = self._INTENSITY_FACTOR.get(req.workload_type, 1.0)
        compute_intensity = round(
            (req.batch_size * (req.input_size**2) * req.iterations * factor) / 1e8,
            4,
        )

        # Target latency derived from deadline and service class
        default_target = self._DEFAULT_TARGET_LATENCY_MS[req.service_class]
        target_latency_ms = (
            float(req.target_latency_ms)
            if req.target_latency_ms is not None
            else round(min(req.deadline_ms * 0.75, default_target), 2)
        )

        # GPU compatibility: cpu_bound_control defaults to False unless explicitly requested
        if req.gpu_compatible is not None:
            gpu_compatible = bool(req.gpu_compatible)
        else:
            gpu_compatible = req.workload_type != WorkloadType.CPU_BOUND_CONTROL

        task_name = req.name or f"{req.workload_type.value}_{req.input_size}x{req.batch_size}"

        return TaskRecord(
            task_id=task_id,
            name=task_name,
            workload_type=req.workload_type,
            service_class=req.service_class,
            input_size=req.input_size,
            batch_size=req.batch_size,
            iterations=req.iterations,
            memory_mb=memory_mb,
            data_transfer_mb=data_transfer_mb,
            compute_intensity=compute_intensity,
            deadline_ms=float(req.deadline_ms),
            target_latency_ms=target_latency_ms,
            cpu_compatible=bool(req.cpu_compatible),
            gpu_compatible=gpu_compatible,
            status=TaskStatus.QUEUED,
            arrival_time=now,
            arrival_iso=arrival_iso,
        )
