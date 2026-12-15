"""Reproducible mixed workload generator for CPU-GPU scheduling."""

from __future__ import annotations

import random
from typing import List

from app.core.schemas import ServiceClass, TaskSubmitRequest, WorkloadType


class WorkloadGenerator:
    """Generates mixed AI inference, training, matrix compute, and background analytics tasks."""

    def generate_batch(
        self,
        count: int = 10,
        seed: int = 42,
        include_gpu_heavy: bool = True,
        include_memory_stress: bool = False,
        simulate_only: bool = False,
    ) -> List[TaskSubmitRequest]:
        rng = random.Random(seed)
        tasks: List[TaskSubmitRequest] = []

        workload_choices = [
            WorkloadType.AI_INFERENCE,
            WorkloadType.AI_INFERENCE,
            WorkloadType.MATRIX_COMPUTE,
            WorkloadType.BACKGROUND_ANALYTICS,
            WorkloadType.CPU_BOUND_CONTROL,
        ]
        if include_gpu_heavy:
            workload_choices.append(WorkloadType.AI_TRAINING)

        for idx in range(count):
            wtype = rng.choice(workload_choices)

            if wtype == WorkloadType.AI_INFERENCE:
                service_class = rng.choice([ServiceClass.REALTIME, ServiceClass.INTERACTIVE])
                input_size = rng.choice([256, 512, 768, 1024, 1536])
                batch_size = rng.choice([8, 16, 32, 64, 128])
                iterations = rng.choice([1, 2, 4])
                deadline_ms = (
                    rng.uniform(45.0, 140.0)
                    if service_class == ServiceClass.REALTIME
                    else rng.uniform(120.0, 450.0)
                )
                memory_mb = None
                gpu_compatible = True

            elif wtype == WorkloadType.AI_TRAINING:
                service_class = rng.choice([ServiceClass.INTERACTIVE, ServiceClass.BATCH])
                input_size = rng.choice([512, 1024, 1536, 2048])
                batch_size = rng.choice([32, 64, 128, 256])
                iterations = rng.choice([3, 5, 8])
                deadline_ms = rng.uniform(350.0, 2200.0)
                memory_mb = (
                    round(rng.uniform(18000.0, 28000.0), 1)
                    if include_memory_stress and idx % 7 == 0
                    else None
                )
                gpu_compatible = True

            elif wtype == WorkloadType.MATRIX_COMPUTE:
                service_class = rng.choice(
                    [ServiceClass.REALTIME, ServiceClass.INTERACTIVE, ServiceClass.BATCH]
                )
                input_size = rng.choice([512, 1024, 2048, 3072])
                batch_size = rng.choice([1, 4, 8, 16])
                iterations = rng.choice([1, 2, 3])
                deadline_ms = rng.uniform(90.0, 900.0)
                memory_mb = None
                gpu_compatible = True

            elif wtype == WorkloadType.BACKGROUND_ANALYTICS:
                service_class = rng.choice([ServiceClass.BATCH, ServiceClass.BACKGROUND])
                input_size = rng.choice([128, 256, 512, 1024])
                batch_size = rng.choice([16, 64, 128])
                iterations = rng.choice([1, 2])
                deadline_ms = rng.uniform(900.0, 5000.0)
                memory_mb = None
                gpu_compatible = rng.choice([True, True, False])

            else:  # CPU_BOUND_CONTROL
                service_class = rng.choice([ServiceClass.INTERACTIVE, ServiceClass.BACKGROUND])
                input_size = rng.choice([64, 128, 256, 512])
                batch_size = rng.choice([1, 4, 16])
                iterations = rng.choice([1, 2, 3])
                deadline_ms = rng.uniform(180.0, 1500.0)
                memory_mb = None
                gpu_compatible = False

            tasks.append(
                TaskSubmitRequest(
                    name=f"{wtype.value}-{idx + 1:02d}",
                    workload_type=wtype,
                    input_size=input_size,
                    batch_size=batch_size,
                    memory_mb=memory_mb,
                    deadline_ms=round(deadline_ms, 2),
                    service_class=service_class,
                    cpu_compatible=True,
                    gpu_compatible=gpu_compatible,
                    iterations=iterations,
                    simulate_only=simulate_only,
                )
            )

        return tasks
