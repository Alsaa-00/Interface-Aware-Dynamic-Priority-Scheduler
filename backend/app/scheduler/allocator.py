"""Interface-Aware CPU-GPU Resource Allocation Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.core.config import SchedulerConfig
from app.core.schemas import DeviceType, TaskRecord


@dataclass
class AllocationDecision:
    device: DeviceType
    reason: str
    estimated_transfer_time_ms: float
    estimated_cpu_completion_ms: float
    estimated_gpu_completion_ms: Optional[float]
    gpu_feasible: bool
    resource_analysis: Optional[Dict[str, Any]] = None


class InterfaceAwareAllocator:
    """Evaluates CPU vs NVIDIA GPU placement accounting for PCIe transfer, VRAM, and contention."""

    def estimate_pcie_transfer_ms(
        self, task: TaskRecord, config: SchedulerConfig
    ) -> float:
        """Estimate Host-to-Device + Device-to-Host PCIe transfer overhead in milliseconds."""
        if task.data_transfer_mb <= 0:
            return 0.0
        bw_mb_per_ms = max(1.0, config.assumed_pcie_bandwidth_mb_s / 1000.0)
        return round(
            (task.data_transfer_mb / bw_mb_per_ms) + config.gpu_launch_overhead_ms,
            3,
        )

    def select_device(
        self,
        task: TaskRecord,
        resource_snapshot: Dict[str, Any],
        config: SchedulerConfig,
        category_device_counts: Optional[Dict[str, int]] = None,
        cpu_slot_available: bool = True,
        gpu_slot_available: bool = True,
        allow_simulated_gpu: bool = False,
        simulated_gpu_vram_mb: float = 8192.0,
    ) -> AllocationDecision:
        summary = resource_snapshot.get("summary", {})
        sched_load = resource_snapshot.get("scheduler_load", {})

        cpu_util = float(summary.get("cpu_utilization_pct") or 0.0)
        gpu_util = float(summary.get("gpu_utilization_pct") or 0.0)
        cuda_available = bool(summary.get("cuda_available")) or allow_simulated_gpu
        gpu_name = summary.get("gpu_name") or ("Simulated GPU" if allow_simulated_gpu else "None")

        free_vram_mb = (
            float(summary["gpu_memory_free_mb"])
            if summary.get("gpu_memory_free_mb") is not None
            else (simulated_gpu_vram_mb if allow_simulated_gpu else 0.0)
        )

        cpu_active = int(sched_load.get("cpu_active_tasks") or 0)
        gpu_active = int(sched_load.get("gpu_active_tasks") or 0)

        pred_cpu_ms = float(task.predicted_cpu_time_ms or 25.0)
        pred_gpu_ms = (
            float(task.predicted_gpu_time_ms)
            if task.predicted_gpu_time_ms is not None
            else None
        )

        # Estimate queue & contention delay
        cpu_contention_factor = 1.0 + max(0.0, cpu_util - 50.0) / 100.0
        cpu_queue_delay_ms = cpu_active * 12.0 * cpu_contention_factor
        est_cpu_completion = round(cpu_queue_delay_ms + pred_cpu_ms * cpu_contention_factor, 3)

        transfer_ms = self.estimate_pcie_transfer_ms(task, config)
        required_vram = round(task.memory_mb + config.gpu_memory_safety_margin_mb, 2)

        def _make_analysis(
            selected: DeviceType,
            reason_text: str,
            gpu_feasible_flag: bool,
            xfer_ms_used: float,
            est_gpu_comp: Optional[float],
            gpu_cont_factor: Optional[float] = None,
            gpu_q_delay: Optional[float] = None,
            fairness_pen: Optional[float] = None,
            eff_gpu_cost: Optional[float] = None,
        ) -> Dict[str, Any]:
            return {
                "selected_device": selected.value,
                "reason": reason_text,
                "gpu_feasible": gpu_feasible_flag,
                "cpu": {
                    "cpu_compatible": task.cpu_compatible,
                    "cpu_utilization_pct": round(cpu_util, 2),
                    "cpu_active_tasks": cpu_active,
                    "cpu_slot_available": cpu_slot_available,
                    "cpu_contention_factor": round(cpu_contention_factor, 4),
                    "cpu_queue_delay_ms": round(cpu_queue_delay_ms, 3),
                    "predicted_cpu_time_ms": round(pred_cpu_ms, 3),
                    "estimated_cpu_completion_ms": est_cpu_completion,
                },
                "gpu": {
                    "gpu_compatible": task.gpu_compatible,
                    "cuda_available": cuda_available,
                    "gpu_name": gpu_name if cuda_available else None,
                    "gpu_utilization_pct": round(gpu_util, 2) if summary.get("gpu_utilization_pct") is not None else None,
                    "gpu_active_tasks": gpu_active,
                    "gpu_slot_available": gpu_slot_available,
                    "free_vram_mb": round(free_vram_mb, 2) if (summary.get("gpu_memory_free_mb") is not None or allow_simulated_gpu) else None,
                    "task_memory_mb": round(task.memory_mb, 2),
                    "gpu_memory_safety_margin_mb": round(config.gpu_memory_safety_margin_mb, 2),
                    "required_vram_mb": required_vram,
                    "vram_sufficient": bool(cuda_available and free_vram_mb >= required_vram),
                    "data_transfer_mb": round(task.data_transfer_mb, 3),
                    "assumed_pcie_bandwidth_mb_s": round(config.assumed_pcie_bandwidth_mb_s, 1),
                    "gpu_launch_overhead_ms": round(config.gpu_launch_overhead_ms, 3),
                    "estimated_transfer_time_ms": round(xfer_ms_used, 3),
                    "gpu_contention_factor": round(gpu_cont_factor, 4) if gpu_cont_factor is not None else None,
                    "gpu_queue_delay_ms": round(gpu_q_delay, 3) if gpu_q_delay is not None else None,
                    "predicted_gpu_time_ms": round(pred_gpu_ms, 3) if pred_gpu_ms is not None else None,
                    "fairness_penalty_ms": round(fairness_pen, 3) if fairness_pen is not None else None,
                    "estimated_gpu_completion_ms": est_gpu_comp,
                    "effective_gpu_cost_ms": round(eff_gpu_cost, 3) if eff_gpu_cost is not None else None,
                },
            }

        # Check GPU feasibility
        if not task.gpu_compatible:
            reason_txt = (
                f"Assigned to CPU: workload type '{task.workload_type.value}' is marked GPU-incompatible "
                f"(estimated CPU completion {est_cpu_completion:.1f} ms)."
            )
            return AllocationDecision(
                device=DeviceType.CPU,
                reason=reason_txt,
                estimated_transfer_time_ms=0.0,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=None,
                gpu_feasible=False,
                resource_analysis=_make_analysis(DeviceType.CPU, reason_txt, False, 0.0, None),
            )

        if not cuda_available:
            reason_txt = (
                f"Fallback to CPU: CUDA/NVIDIA GPU is unavailable in the current runtime "
                f"(estimated CPU completion {est_cpu_completion:.1f} ms)."
            )
            return AllocationDecision(
                device=DeviceType.CPU,
                reason=reason_txt,
                estimated_transfer_time_ms=0.0,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=None,
                gpu_feasible=False,
                resource_analysis=_make_analysis(DeviceType.CPU, reason_txt, False, 0.0, None),
            )

        if free_vram_mb < required_vram:
            reason_txt = (
                f"Fallback to CPU: task requires {task.memory_mb:.0f} MB (+{config.gpu_memory_safety_margin_mb:.0f} MB margin) "
                f"VRAM, exceeding available GPU memory ({free_vram_mb:.0f} MB)."
            )
            return AllocationDecision(
                device=DeviceType.CPU,
                reason=reason_txt,
                estimated_transfer_time_ms=transfer_ms,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=None,
                gpu_feasible=False,
                resource_analysis=_make_analysis(DeviceType.CPU, reason_txt, False, transfer_ms, None),
            )

        if pred_gpu_ms is None:
            pred_gpu_ms = pred_cpu_ms * 0.4

        gpu_contention_factor = 1.0 + max(0.0, gpu_util - 60.0) / 100.0
        gpu_queue_delay_ms = gpu_active * 10.0 * gpu_contention_factor
        est_gpu_completion = round(
            gpu_queue_delay_ms + transfer_ms + pred_gpu_ms * gpu_contention_factor, 3
        )

        # Weighted resource sharing penalty if one category dominates GPU
        fairness_penalty_ms = 0.0
        if category_device_counts:
            cat_gpu_count = category_device_counts.get(f"{task.workload_type.value}:GPU", 0)
            cat_cpu_count = category_device_counts.get(f"{task.workload_type.value}:CPU", 0)
            if cat_gpu_count > cat_cpu_count + 3:
                fairness_penalty_ms = config.fairness_penalty_weight * (cat_gpu_count - cat_cpu_count) * 4.0

        effective_gpu_cost = est_gpu_completion + fairness_penalty_ms

        # Contention / slot availability aware decision
        if not gpu_slot_available and cpu_slot_available and est_cpu_completion <= task.deadline_ms:
            reason_txt = (
                f"Assigned to CPU due to GPU concurrency saturation ({gpu_active} active GPU tasks); "
                f"CPU slot is free and meets {task.deadline_ms:.0f} ms deadline ({est_cpu_completion:.1f} ms est.)."
            )
            return AllocationDecision(
                device=DeviceType.CPU,
                reason=reason_txt,
                estimated_transfer_time_ms=transfer_ms,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=est_gpu_completion,
                gpu_feasible=True,
                resource_analysis=_make_analysis(
                    DeviceType.CPU, reason_txt, True, transfer_ms, est_gpu_completion,
                    gpu_contention_factor, gpu_queue_delay_ms, fairness_penalty_ms, effective_gpu_cost
                ),
            )

        if not cpu_slot_available and gpu_slot_available:
            reason_txt = (
                f"Assigned to GPU ({gpu_name}): CPU slots saturated while GPU slot is available "
                f"(est. GPU completion {est_gpu_completion:.1f} ms incl. {transfer_ms:.2f} ms PCIe overhead)."
            )
            return AllocationDecision(
                device=DeviceType.GPU,
                reason=reason_txt,
                estimated_transfer_time_ms=transfer_ms,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=est_gpu_completion,
                gpu_feasible=True,
                resource_analysis=_make_analysis(
                    DeviceType.GPU, reason_txt, True, transfer_ms, est_gpu_completion,
                    gpu_contention_factor, gpu_queue_delay_ms, fairness_penalty_ms, effective_gpu_cost
                ),
            )

        if effective_gpu_cost < est_cpu_completion:
            speedup = est_cpu_completion / max(est_gpu_completion, 0.1)
            reason_txt = (
                f"Assigned to GPU ({gpu_name}): predicted GPU completion ({est_gpu_completion:.1f} ms, "
                f"incl. {transfer_ms:.2f} ms est. PCIe transfer for {task.data_transfer_mb:.1f} MB) is "
                f"{speedup:.2f}x faster than CPU ({est_cpu_completion:.1f} ms), and free VRAM "
                f"({free_vram_mb:.0f} MB) satisfies {task.memory_mb:.0f} MB requirement."
            )
            return AllocationDecision(
                device=DeviceType.GPU,
                reason=reason_txt,
                estimated_transfer_time_ms=transfer_ms,
                estimated_cpu_completion_ms=est_cpu_completion,
                estimated_gpu_completion_ms=est_gpu_completion,
                gpu_feasible=True,
                resource_analysis=_make_analysis(
                    DeviceType.GPU, reason_txt, True, transfer_ms, est_gpu_completion,
                    gpu_contention_factor, gpu_queue_delay_ms, fairness_penalty_ms, effective_gpu_cost
                ),
            )

        reason_txt = (
            f"Assigned to CPU: PCIe data-transfer ({transfer_ms:.2f} ms) + GPU execution/contention "
            f"({est_gpu_completion:.1f} ms) offers no gain over CPU ({est_cpu_completion:.1f} ms)."
        )
        return AllocationDecision(
            device=DeviceType.CPU,
            reason=reason_txt,
            estimated_transfer_time_ms=transfer_ms,
            estimated_cpu_completion_ms=est_cpu_completion,
            estimated_gpu_completion_ms=est_gpu_completion,
            gpu_feasible=True,
            resource_analysis=_make_analysis(
                DeviceType.CPU, reason_txt, True, transfer_ms, est_gpu_completion,
                gpu_contention_factor, gpu_queue_delay_ms, fairness_penalty_ms, effective_gpu_cost
            ),
        )
