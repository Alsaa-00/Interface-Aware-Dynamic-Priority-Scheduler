"""Comparative discrete-event and real-hardware baseline runner for 5 scheduling policies."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.core.config import SchedulerConfig
from app.core.schemas import (
    AlgorithmName,
    DeviceType,
    ServiceClass,
    TaskRecord,
)
from app.execution.real_executor import RealTaskExecutor
from app.scheduler.allocator import InterfaceAwareAllocator
from app.scheduler.priority_engine import DynamicPriorityEngine


@dataclass
class SimJob:
    task: TaskRecord
    arrival_ms: float
    cpu_exec_ms: float
    gpu_exec_ms: float
    transfer_ms: float
    remaining_ms: float = 0.0
    assigned_device: Optional[DeviceType] = None
    first_start_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    total_wait_ms: float = 0.0
    exec_time_ms: float = 0.0
    transfer_overhead_ms: float = 0.0
    sched_overhead_ms: float = 0.0


def _jains_fairness_index(values: List[float]) -> float:
    if not values:
        return 1.0
    n = len(values)
    s = sum(values)
    sq = sum(v * v for v in values)
    if sq <= 0:
        return 1.0
    return round((s * s) / (n * sq), 4)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class ComparativeBenchmarkRunner:
    """Runs identical mixed workloads across FCFS, Round Robin, Static Priority, SJF, and IADPS."""

    _STATIC_PRIO = {
        ServiceClass.REALTIME: 4,
        ServiceClass.INTERACTIVE: 3,
        ServiceClass.BATCH: 2,
        ServiceClass.BACKGROUND: 1,
    }

    def __init__(self) -> None:
        self.priority_engine = DynamicPriorityEngine()
        self.allocator = InterfaceAwareAllocator()
        self.real_executor = RealTaskExecutor()

    def run_policy(
        self,
        algorithm: AlgorithmName,
        base_tasks: List[TaskRecord],
        config: SchedulerConfig,
        gpu_available: bool,
        gpu_vram_mb: float,
        mode: str = "simulated",
    ) -> Dict[str, Any]:
        """Execute a single scheduling policy on a cloned copy of the workload."""
        if mode == "real_subset":
            return self._run_real_subset_policy(
                algorithm=algorithm,
                base_tasks=base_tasks,
                config=config,
                gpu_available=gpu_available,
                gpu_vram_mb=gpu_vram_mb,
            )
        return self._run_simulated_policy(
            algorithm=algorithm,
            base_tasks=base_tasks,
            config=config,
            gpu_available=gpu_available,
            gpu_vram_mb=gpu_vram_mb,
        )

    def _build_sim_jobs(
        self, base_tasks: List[TaskRecord], config: SchedulerConfig
    ) -> List[SimJob]:
        jobs: List[SimJob] = []
        # Deterministic staggered arrivals (e.g., bursts every 8-22 ms)
        t0 = base_tasks[0].arrival_time if base_tasks else 0.0
        for idx, orig in enumerate(base_tasks):
            t = copy.deepcopy(orig)
            # Use relative arrival offsets if provided, else burst arrivals
            rel_ms = max(0.0, (t.arrival_time - t0) * 1000.0)
            if rel_ms == 0.0 and idx > 0:
                rel_ms = float(idx * 10.0)
            t.arrival_time = rel_ms / 1000.0
            cpu_ms = float(t.predicted_cpu_time_ms or 35.0)
            gpu_ms = float(t.predicted_gpu_time_ms or (cpu_ms * 0.35))
            xfer_ms = self.allocator.estimate_pcie_transfer_ms(t, config)
            jobs.append(
                SimJob(
                    task=t,
                    arrival_ms=rel_ms,
                    cpu_exec_ms=cpu_ms,
                    gpu_exec_ms=gpu_ms,
                    transfer_ms=xfer_ms,
                )
            )
        jobs.sort(key=lambda j: j.arrival_ms)
        return jobs

    def _run_simulated_policy(
        self,
        algorithm: AlgorithmName,
        base_tasks: List[TaskRecord],
        config: SchedulerConfig,
        gpu_available: bool,
        gpu_vram_mb: float,
    ) -> Dict[str, Any]:
        jobs = self._build_sim_jobs(base_tasks, config)
        n_tasks = len(jobs)
        if n_tasks == 0:
            return {"algorithm": algorithm.value, "mode": "SIMULATED", "metrics": {}}

        # Resource workers: CPU slots and GPU slots
        cpu_slots = [0.0 for _ in range(max(1, config.max_concurrent_cpu_tasks))]
        gpu_slots = [0.0 for _ in range(max(1, config.max_concurrent_gpu_tasks))] if gpu_available else []

        # Track active GPU memory reservations: list of (finish_ms, memory_mb)
        gpu_mem_reservations: List[tuple[float, float]] = []
        category_device_counts: Dict[str, int] = {}

        if algorithm == AlgorithmName.ROUND_ROBIN:
            return self._simulate_round_robin(
                jobs=jobs,
                config=config,
                gpu_available=gpu_available,
                gpu_vram_mb=gpu_vram_mb,
            )

        ready: List[SimJob] = []
        pending = list(jobs)
        completed: List[SimJob] = []
        now_ms = 0.0

        while pending or ready:
            # Admit all jobs arrived by now_ms
            while pending and pending[0].arrival_ms <= now_ms:
                ready.append(pending.pop(0))

            # If nothing ready yet, advance clock to next arrival
            if not ready and pending:
                now_ms = max(now_ms, pending[0].arrival_ms)
                while pending and pending[0].arrival_ms <= now_ms:
                    ready.append(pending.pop(0))

            # Prune expired VRAM reservations
            gpu_mem_reservations = [(fin, mem) for (fin, mem) in gpu_mem_reservations if fin > now_ms]
            used_vram = sum(mem for _, mem in gpu_mem_reservations)
            free_vram = max(0.0, gpu_vram_mb - used_vram)

            # Find earliest available slot time on CPU and GPU
            cpu_slots.sort()
            if gpu_slots:
                gpu_slots.sort()

            cpu_free_at = cpu_slots[0]
            gpu_free_at = gpu_slots[0] if gpu_slots else float("inf")
            earliest_slot = min(cpu_free_at, gpu_free_at)
            if earliest_slot > now_ms:
                now_ms = earliest_slot
                while pending and pending[0].arrival_ms <= now_ms:
                    ready.append(pending.pop(0))
                gpu_mem_reservations = [(fin, mem) for (fin, mem) in gpu_mem_reservations if fin > now_ms]
                used_vram = sum(mem for _, mem in gpu_mem_reservations)
                free_vram = max(0.0, gpu_vram_mb - used_vram)

            # Select next job from ready queue based on policy
            t_sched0 = time.perf_counter()
            if algorithm == AlgorithmName.FCFS:
                ready.sort(key=lambda j: j.arrival_ms)
                chosen = ready.pop(0)
                dev = self._baseline_device_pick(
                    chosen, gpu_available, free_vram, config, gpu_free_at <= now_ms, cpu_free_at <= now_ms
                )
            elif algorithm == AlgorithmName.STATIC_PRIORITY:
                ready.sort(key=lambda j: (-self._STATIC_PRIO[j.task.service_class], j.arrival_ms))
                chosen = ready.pop(0)
                dev = self._baseline_device_pick(
                    chosen, gpu_available, free_vram, config, gpu_free_at <= now_ms, cpu_free_at <= now_ms
                )
            elif algorithm == AlgorithmName.SJF:
                ready.sort(
                    key=lambda j: (
                        min(j.cpu_exec_ms, j.gpu_exec_ms + j.transfer_ms)
                        if (gpu_available and j.task.gpu_compatible and j.task.memory_mb <= free_vram)
                        else j.cpu_exec_ms,
                        j.arrival_ms,
                    )
                )
                chosen = ready.pop(0)
                dev = self._baseline_device_pick(
                    chosen, gpu_available, free_vram, config, gpu_free_at <= now_ms, cpu_free_at <= now_ms
                )
            else:  # IADPS
                # Recalculate dynamic priority & aging at now_ms (in seconds)
                for j in ready:
                    self.priority_engine.compute_priority(
                        j.task, config, now=now_ms / 1000.0, record_history=False
                    )
                ready.sort(key=lambda j: (-j.task.dynamic_priority_score, j.arrival_ms))
                chosen = ready.pop(0)

                cpu_busy_count = sum(1 for s in cpu_slots if s > now_ms)
                gpu_busy_count = sum(1 for s in gpu_slots if s > now_ms)
                sim_snap = {
                    "summary": {
                        "cpu_utilization_pct": min(98.0, (cpu_busy_count / len(cpu_slots)) * 85.0),
                        "gpu_utilization_pct": (
                            min(98.0, (gpu_busy_count / max(1, len(gpu_slots))) * 88.0)
                            if gpu_available
                            else 0.0
                        ),
                        "gpu_memory_free_mb": free_vram,
                        "cuda_available": gpu_available,
                        "gpu_name": "Simulated GPU" if gpu_available else None,
                    },
                    "scheduler_load": {
                        "cpu_active_tasks": cpu_busy_count,
                        "gpu_active_tasks": gpu_busy_count,
                    },
                }
                decision = self.allocator.select_device(
                    task=chosen.task,
                    resource_snapshot=sim_snap,
                    config=config,
                    category_device_counts=category_device_counts,
                    cpu_slot_available=(cpu_free_at <= now_ms),
                    gpu_slot_available=(gpu_free_at <= now_ms) if gpu_slots else False,
                    allow_simulated_gpu=gpu_available,
                    simulated_gpu_vram_mb=gpu_vram_mb,
                )
                dev = decision.device
                cat_key = f"{chosen.task.workload_type.value}:{dev.value}"
                category_device_counts[cat_key] = category_device_counts.get(cat_key, 0) + 1

            chosen.sched_overhead_ms = (time.perf_counter() - t_sched0) * 1000.0
            chosen.assigned_device = dev

            if dev == DeviceType.GPU and gpu_slots:
                start_ms = max(now_ms, gpu_slots[0])
                exec_dur = chosen.gpu_exec_ms + chosen.transfer_ms
                finish_ms = start_ms + exec_dur
                gpu_slots[0] = finish_ms
                gpu_mem_reservations.append((finish_ms, chosen.task.memory_mb))
                chosen.transfer_overhead_ms = chosen.transfer_ms
            else:
                dev = DeviceType.CPU
                chosen.assigned_device = DeviceType.CPU
                start_ms = max(now_ms, cpu_slots[0])
                exec_dur = chosen.cpu_exec_ms
                finish_ms = start_ms + exec_dur
                cpu_slots[0] = finish_ms
                chosen.transfer_overhead_ms = 0.0

            chosen.first_start_ms = start_ms
            chosen.finish_ms = finish_ms
            chosen.exec_time_ms = exec_dur
            chosen.total_wait_ms = max(0.0, start_ms - chosen.arrival_ms)
            completed.append(chosen)

        return self._aggregate_metrics(
            algorithm=algorithm,
            mode="SIMULATED",
            completed=completed,
            cpu_slots_count=len(cpu_slots),
            gpu_slots_count=len(gpu_slots),
            config=config,
            gpu_vram_mb=gpu_vram_mb,
        )

    def _baseline_device_pick(
        self,
        job: SimJob,
        gpu_available: bool,
        free_vram_mb: float,
        config: SchedulerConfig,
        gpu_slot_free: bool,
        cpu_slot_free: bool,
    ) -> DeviceType:
        gpu_fits = (
            gpu_available
            and job.task.gpu_compatible
            and job.task.memory_mb + config.gpu_memory_safety_margin_mb <= free_vram_mb
        )
        if gpu_fits and gpu_slot_free:
            return DeviceType.GPU
        if gpu_fits and not cpu_slot_free:
            return DeviceType.GPU
        if not job.task.cpu_compatible and gpu_fits:
            return DeviceType.GPU
        # FCFS/Static/SJF greedily prefer GPU when compatible & fits unless CPU is free and GPU is busy
        if gpu_fits and not cpu_slot_free:
            return DeviceType.GPU
        return DeviceType.GPU if (gpu_fits and job.task.workload_type.value in ("ai_training", "matrix_compute", "ai_inference")) else DeviceType.CPU

    def _simulate_round_robin(
        self,
        jobs: List[SimJob],
        config: SchedulerConfig,
        gpu_available: bool,
        gpu_vram_mb: float,
    ) -> Dict[str, Any]:
        quantum = max(5.0, config.rr_quantum_ms)
        ctx_switch_ms = 0.4
        pending = list(jobs)
        ready: List[SimJob] = []
        completed: List[SimJob] = []

        for j in pending:
            gpu_ok = (
                gpu_available
                and j.task.gpu_compatible
                and j.task.memory_mb + config.gpu_memory_safety_margin_mb <= gpu_vram_mb
            )
            j.assigned_device = DeviceType.GPU if gpu_ok else DeviceType.CPU
            if j.assigned_device == DeviceType.GPU:
                j.remaining_ms = j.gpu_exec_ms + j.transfer_ms
                j.transfer_overhead_ms = j.transfer_ms
            else:
                j.remaining_ms = j.cpu_exec_ms
                j.transfer_overhead_ms = 0.0
            j.exec_time_ms = j.remaining_ms

        now_ms = 0.0
        while pending or ready:
            while pending and pending[0].arrival_ms <= now_ms:
                ready.append(pending.pop(0))
            if not ready and pending:
                now_ms = pending[0].arrival_ms
                while pending and pending[0].arrival_ms <= now_ms:
                    ready.append(pending.pop(0))

            t_sched0 = time.perf_counter()
            job = ready.pop(0)
            job.sched_overhead_ms += (time.perf_counter() - t_sched0) * 1000.0

            if job.first_start_ms is None:
                job.first_start_ms = now_ms

            slice_ms = min(quantum, job.remaining_ms)
            now_ms += slice_ms
            job.remaining_ms -= slice_ms

            while pending and pending[0].arrival_ms <= now_ms:
                ready.append(pending.pop(0))

            if job.remaining_ms <= 1e-6:
                job.finish_ms = now_ms
                turnaround = job.finish_ms - job.arrival_ms
                job.total_wait_ms = max(0.0, turnaround - job.exec_time_ms)
                completed.append(job)
            else:
                now_ms += ctx_switch_ms
                ready.append(job)

        return self._aggregate_metrics(
            algorithm=AlgorithmName.ROUND_ROBIN,
            mode="SIMULATED",
            completed=completed,
            cpu_slots_count=1,
            gpu_slots_count=1 if gpu_available else 0,
            config=config,
            gpu_vram_mb=gpu_vram_mb,
        )

    def _run_real_subset_policy(
        self,
        algorithm: AlgorithmName,
        base_tasks: List[TaskRecord],
        config: SchedulerConfig,
        gpu_available: bool,
        gpu_vram_mb: float,
    ) -> Dict[str, Any]:
        """Run a capped real-hardware comparison across policies on actual CPU/CUDA."""
        subset = [copy.deepcopy(t) for t in base_tasks[:12]]
        t_exp_start = time.perf_counter()
        completed: List[SimJob] = []

        # Order tasks by policy
        if algorithm == AlgorithmName.FCFS:
            ordered = sorted(subset, key=lambda t: t.arrival_time)
        elif algorithm == AlgorithmName.STATIC_PRIORITY:
            ordered = sorted(subset, key=lambda t: (-self._STATIC_PRIO[t.service_class], t.arrival_time))
        elif algorithm == AlgorithmName.SJF:
            ordered = sorted(subset, key=lambda t: float(t.predicted_latency_ms or 50.0))
        elif algorithm == AlgorithmName.ROUND_ROBIN:
            ordered = list(subset)
        else:
            for t in subset:
                self.priority_engine.compute_priority(t, config, now=time.time(), record_history=False)
            ordered = sorted(subset, key=lambda t: (-t.dynamic_priority_score, t.arrival_time))

        real_cuda = self.real_executor.cuda_ready() and gpu_available
        for idx, task in enumerate(ordered):
            t_sched0 = time.perf_counter()
            if algorithm == AlgorithmName.IADPS:
                snap = {
                    "summary": {
                        "cpu_utilization_pct": 25.0,
                        "gpu_utilization_pct": 15.0 if real_cuda else 0.0,
                        "gpu_memory_free_mb": gpu_vram_mb,
                        "cuda_available": real_cuda,
                        "gpu_name": "NVIDIA CUDA" if real_cuda else None,
                    },
                    "scheduler_load": {"cpu_active_tasks": 0, "gpu_active_tasks": 0},
                }
                dec = self.allocator.select_device(task, snap, config)
                dev = dec.device
            else:
                dev = (
                    DeviceType.GPU
                    if (real_cuda and task.gpu_compatible and task.memory_mb + config.gpu_memory_safety_margin_mb <= gpu_vram_mb)
                    else DeviceType.CPU
                )
            sched_ms = (time.perf_counter() - t_sched0) * 1000.0
            start_ms = (time.perf_counter() - t_exp_start) * 1000.0
            res = self.real_executor.execute(task, dev)
            end_ms = (time.perf_counter() - t_exp_start) * 1000.0

            job = SimJob(
                task=task,
                arrival_ms=idx * 2.0,
                cpu_exec_ms=res["total_time_ms"],
                gpu_exec_ms=res["compute_time_ms"],
                transfer_ms=res["h2d_time_ms"] + res["d2h_time_ms"],
                assigned_device=dev,
                first_start_ms=start_ms,
                finish_ms=end_ms,
                total_wait_ms=max(0.0, start_ms - idx * 2.0),
                exec_time_ms=res["total_time_ms"],
                transfer_overhead_ms=res["h2d_time_ms"] + res["d2h_time_ms"],
                sched_overhead_ms=sched_ms,
            )
            completed.append(job)

        return self._aggregate_metrics(
            algorithm=algorithm,
            mode="REAL_HARDWARE",
            completed=completed,
            cpu_slots_count=1,
            gpu_slots_count=1 if real_cuda else 0,
            config=config,
            gpu_vram_mb=gpu_vram_mb,
        )

    def _aggregate_metrics(
        self,
        algorithm: AlgorithmName,
        mode: str,
        completed: List[SimJob],
        cpu_slots_count: int,
        gpu_slots_count: int,
        config: SchedulerConfig,
        gpu_vram_mb: float,
    ) -> Dict[str, Any]:
        n = len(completed)
        makespan_ms = max((j.finish_ms or 0.0) for j in completed) - min(j.arrival_ms for j in completed)
        makespan_ms = max(1.0, makespan_ms)

        waits = [j.total_wait_ms for j in completed]
        execs = [j.exec_time_ms for j in completed]
        turnarounds = [max(0.0, (j.finish_ms or 0.0) - j.arrival_ms) for j in completed]
        responses = [max(0.0, (j.first_start_ms or 0.0) - j.arrival_ms) for j in completed]

        sorted_turnarounds = sorted(turnarounds)
        p95_latency = _percentile(sorted_turnarounds, 95.0)
        p99_latency = _percentile(sorted_turnarounds, 99.0)

        deadline_misses = sum(
            1 for j, ta in zip(completed, turnarounds) if ta > j.task.deadline_ms
        )
        deadline_miss_ratio = (deadline_misses / n) * 100.0

        # Starvation: wait exceeded max_wait_threshold (scaled to ms, or >= 3x task deadline for fast sims)
        starv_thresh_ms = min(config.max_wait_threshold_sec * 1000.0, 400.0)
        starved = sum(1 for w in waits if w > starv_thresh_ms)
        starvation_rate = (starved / n) * 100.0

        cpu_jobs = [j for j in completed if j.assigned_device == DeviceType.CPU]
        gpu_jobs = [j for j in completed if j.assigned_device == DeviceType.GPU]

        total_cpu_busy = sum(j.exec_time_ms for j in cpu_jobs)
        total_gpu_busy = sum(j.exec_time_ms for j in gpu_jobs)

        cpu_util = min(100.0, (total_cpu_busy / (makespan_ms * max(1, cpu_slots_count))) * 100.0)
        gpu_util = (
            min(100.0, (total_gpu_busy / (makespan_ms * max(1, gpu_slots_count))) * 100.0)
            if gpu_slots_count > 0
            else 0.0
        )

        avg_gpu_mem = (
            sum(j.task.memory_mb for j in gpu_jobs) / len(gpu_jobs)
            if gpu_jobs
            else 0.0
        )
        avg_xfer = sum(j.transfer_overhead_ms for j in completed) / n
        total_xfer = sum(j.transfer_overhead_ms for j in completed)
        xfer_pct = (total_xfer / max(1.0, sum(execs))) * 100.0
        avg_sched = sum(j.sched_overhead_ms for j in completed) / n

        # Fairness over normalized service rate (exec / turnaround)
        service_ratios = [min(1.0, j.exec_time_ms / max(ta, 0.1)) for j, ta in zip(completed, turnarounds)]
        fairness = _jains_fairness_index(service_ratios)

        throughput_tps = (n / (makespan_ms / 1000.0))

        return {
            "algorithm": algorithm.value,
            "mode": mode,
            "tasks_completed": n,
            "cpu_tasks": len(cpu_jobs),
            "gpu_tasks": len(gpu_jobs),
            "avg_execution_time_ms": round(sum(execs) / n, 3),
            "avg_waiting_time_ms": round(sum(waits) / n, 3),
            "avg_turnaround_time_ms": round(sum(turnarounds) / n, 3),
            "avg_response_time_ms": round(sum(responses) / n, 3),
            "p95_latency_ms": round(p95_latency, 3),
            "p99_latency_ms": round(p99_latency, 3),
            "deadline_misses": deadline_misses,
            "deadline_miss_ratio_pct": round(deadline_miss_ratio, 2),
            "throughput_tps": round(throughput_tps, 3),
            "makespan_ms": round(makespan_ms, 2),
            "cpu_utilization_pct": round(cpu_util, 2),
            "gpu_utilization_pct": round(gpu_util, 2),
            "avg_gpu_memory_used_mb": round(avg_gpu_mem, 2),
            "gpu_vram_capacity_mb": round(gpu_vram_mb, 2) if gpu_slots_count > 0 else 0.0,
            "avg_transfer_overhead_ms": round(avg_xfer, 3),
            "transfer_overhead_pct": round(xfer_pct, 2),
            "avg_scheduling_overhead_ms": round(avg_sched, 4),
            "fairness_index": fairness,
            "starvation_rate_pct": round(starvation_rate, 2),
        }
