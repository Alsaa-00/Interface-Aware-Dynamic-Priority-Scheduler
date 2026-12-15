"""Automatic Dynamic Scheduling Engine service coordinating intake, ML, aging, allocation, and execution."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from app.core.config import SchedulerConfig
from app.core.schemas import (
    DeviceType,
    ExecutionMode,
    SchedulerConfigUpdate,
    TaskRecord,
    TaskStatus,
    TaskSubmitRequest,
)
from app.database.db import DatabaseManager
from app.execution.real_executor import RealTaskExecutor
from app.ml.predictor import MLPredictionEngine
from app.monitoring.telemetry import TelemetryCollector
from app.resources.resource_manager import ResourceManager
from app.scheduler.allocator import InterfaceAwareAllocator
from app.scheduler.priority_engine import DynamicPriorityEngine
from app.workload.characterizer import WorkloadCharacterizer

logger = logging.getLogger(__name__)


class IADPSSchedulerService:
    """Thread-safe automatic scheduling daemon and pipeline coordinator."""

    def __init__(
        self,
        db: DatabaseManager,
        resource_manager: ResourceManager,
        ml_engine: MLPredictionEngine,
        telemetry: TelemetryCollector,
        on_update_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.db = db
        self.resource_manager = resource_manager
        self.ml_engine = ml_engine
        self.telemetry = telemetry
        self.on_update_callback = on_update_callback

        self.config = SchedulerConfig()
        saved_cfg = self.db.load_scheduler_config()
        if saved_cfg:
            self._apply_config_dict(saved_cfg)

        self.characterizer = WorkloadCharacterizer()
        self.priority_engine = DynamicPriorityEngine()
        self.allocator = InterfaceAwareAllocator()
        self.executor = RealTaskExecutor()

        self._lock = threading.RLock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._queued_tasks: Dict[str, TaskRecord] = {}
        self._running_tasks: Dict[str, TaskRecord] = {}
        self._cpu_active_ids: set[str] = set()
        self._gpu_active_ids: set[str] = set()
        self._category_device_counts: Dict[str, int] = {}

        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="iadps-exec")
        self._start_time = time.time()
        self._last_tick_time: Optional[float] = None
        self._scheduling_cycles = 0

        # Recover any leftover QUEUED tasks from DB (mark orphaned RUNNING tasks as FAILED)
        self._recover_from_db()

    def _recover_from_db(self) -> None:
        for task in self.db.list_tasks(limit=200):
            if task.status == TaskStatus.RUNNING:
                task.status = TaskStatus.FAILED
                task.error_message = "Interrupted during previous backend shutdown."
                self.db.upsert_task(task)
            elif task.status == TaskStatus.QUEUED:
                self._queued_tasks[task.task_id] = task

    def _apply_config_dict(self, cfg: Dict[str, Any]) -> None:
        for key, val in cfg.items():
            if hasattr(self.config, key) and val is not None:
                setattr(self.config, key, val)

    def start(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._scheduler_loop, name="iadps-scheduler-loop", daemon=True
        )
        self._worker_thread.start()
        logger.info("IADPS dynamic scheduler loop started.")

    def stop(self) -> None:
        self._stop_event.set()
        self._wakeup.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._pool.shutdown(wait=False)
        logger.info("IADPS dynamic scheduler loop stopped.")

    def update_config(self, update: SchedulerConfigUpdate) -> Dict[str, Any]:
        with self._lock:
            for field_name, value in update.model_dump(exclude_none=True).items():
                if hasattr(self.config, field_name):
                    setattr(self.config, field_name, value)
            cfg_dict = self.config.to_dict()
            self.db.save_scheduler_config(cfg_dict, datetime.now(timezone.utc).isoformat())
        self._wakeup.set()
        return cfg_dict

    def submit_task(self, req: TaskSubmitRequest) -> TaskRecord:
        """Full intake pipeline: characterize -> ML predict -> dynamic priority -> enqueue -> wake scheduler."""
        t0 = time.perf_counter()
        task = self.characterizer.characterize(req)

        with self._lock:
            snap = self.resource_manager.get_snapshot(
                cpu_active_tasks=len(self._cpu_active_ids),
                gpu_active_tasks=len(self._gpu_active_ids),
                queued_tasks=len(self._queued_tasks),
                active_gpu_task_ids=list(self._gpu_active_ids),
            )
        task = self.ml_engine.predict_for_task(task, snap)
        task = self.priority_engine.compute_priority(task, self.config, now=task.arrival_time)
        task.scheduling_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Pre-compute an initial placement preview before dispatch
        preview = self.allocator.select_device(
            task=task,
            resource_snapshot=snap,
            config=self.config,
            category_device_counts=self._category_device_counts,
            allow_simulated_gpu=req.simulate_only,
        )
        task.estimated_transfer_time_ms = preview.estimated_transfer_time_ms
        task.estimated_cpu_completion_ms = preview.estimated_cpu_completion_ms
        task.estimated_gpu_completion_ms = preview.estimated_gpu_completion_ms
        task.scheduling_decision_reason = preview.reason

        with self._lock:
            breakdown = dict(task.math_breakdown or {})
            breakdown["resource_allocation"] = preview.resource_analysis
            breakdown["queue_rank"] = len(self._queued_tasks) + 1
            breakdown["queue_size"] = len(self._queued_tasks) + 1
            task.math_breakdown = breakdown
            self._queued_tasks[task.task_id] = task
            self.db.upsert_task(task)

        self._wakeup.set()
        self._emit_live_update()
        return task

    def cancel_task(self, task_id: str) -> Optional[TaskRecord]:
        """Cancel a QUEUED task safely; RUNNING tasks are never forcefully migrated/aborted mid-kernel."""
        with self._lock:
            task = self._queued_tasks.pop(task_id, None)
            if task is not None:
                task.status = TaskStatus.CANCELLED
                task.completion_time = time.time()
                task.scheduling_decision_reason = "Cancelled while queued before dispatch."
                self.db.upsert_task(task)
                self._emit_live_update()
                return task
            existing = self.db.get_task(task_id)
            return existing

    def trigger_schedule_cycle(self) -> Dict[str, Any]:
        """Run one immediate scheduling cycle (used by POST /api/scheduler/run and tests)."""
        dispatched = self._run_scheduling_cycle()
        return {
            "dispatched_count": dispatched,
            "status": self.get_status(),
        }

    def _scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._run_scheduling_cycle()
            except Exception as exc:
                logger.exception("Error in scheduler cycle: %s", exc)
            self._wakeup.wait(timeout=self.config.scheduler_tick_interval_sec)
            self._wakeup.clear()

    def _run_scheduling_cycle(self) -> int:
        now = time.time()
        dispatched_count = 0

        with self._lock:
            self._scheduling_cycles += 1
            self._last_tick_time = now

            snap = self.resource_manager.get_snapshot(
                cpu_active_tasks=len(self._cpu_active_ids),
                gpu_active_tasks=len(self._gpu_active_ids),
                queued_tasks=len(self._queued_tasks),
                active_gpu_task_ids=list(self._gpu_active_ids),
            )

            # Recalculate dynamic priority & aging for every queued task
            for task in self._queued_tasks.values():
                self.priority_engine.compute_priority(task, self.config, now=now)

            # Sort queued tasks by dynamic priority (desc), then arrival_time (asc)
            ordered_queue = sorted(
                self._queued_tasks.values(),
                key=lambda t: (-t.dynamic_priority_score, t.arrival_time),
            )
            q_size = len(ordered_queue)
            for idx, q_task in enumerate(ordered_queue):
                q_bd = dict(q_task.math_breakdown or {})
                q_bd["queue_rank"] = idx + 1
                q_bd["queue_size"] = q_size
                q_task.math_breakdown = q_bd
                self.db.upsert_task(q_task)

            for task in ordered_queue:
                cpu_slot = len(self._cpu_active_ids) < self.config.max_concurrent_cpu_tasks
                gpu_slot = len(self._gpu_active_ids) < self.config.max_concurrent_gpu_tasks
                if not cpu_slot and not gpu_slot:
                    break

                t_sched_0 = time.perf_counter()
                decision = self.allocator.select_device(
                    task=task,
                    resource_snapshot=snap,
                    config=self.config,
                    category_device_counts=self._category_device_counts,
                    cpu_slot_available=cpu_slot,
                    gpu_slot_available=gpu_slot,
                )

                chosen_device = decision.device
                if chosen_device == DeviceType.GPU and not gpu_slot:
                    if cpu_slot and task.cpu_compatible:
                        chosen_device = DeviceType.CPU
                        decision.reason += " (Dispatched to CPU because GPU worker slots are full.)"
                    else:
                        continue
                elif chosen_device == DeviceType.CPU and not cpu_slot:
                    continue

                # Dispatch task
                self._queued_tasks.pop(task.task_id, None)
                task.status = TaskStatus.RUNNING
                task.selected_device = chosen_device
                task.start_time = now
                task.waiting_time_ms = round(max(0.0, (now - task.arrival_time) * 1000.0), 2)
                task.estimated_transfer_time_ms = decision.estimated_transfer_time_ms
                task.estimated_cpu_completion_ms = decision.estimated_cpu_completion_ms
                task.estimated_gpu_completion_ms = decision.estimated_gpu_completion_ms
                task.scheduling_decision_reason = decision.reason
                task.scheduling_overhead_ms = round(
                    (task.scheduling_overhead_ms or 0.0) + (time.perf_counter() - t_sched_0) * 1000.0,
                    3,
                )
                d_bd = dict(task.math_breakdown or {})
                if decision.resource_analysis is not None:
                    ra = dict(decision.resource_analysis)
                    ra["selected_device"] = chosen_device.value
                    ra["reason"] = decision.reason
                    d_bd["resource_allocation"] = ra
                task.math_breakdown = d_bd

                cat_key = f"{task.workload_type.value}:{chosen_device.value}"
                self._category_device_counts[cat_key] = self._category_device_counts.get(cat_key, 0) + 1

                self._running_tasks[task.task_id] = task
                if chosen_device == DeviceType.GPU:
                    self._gpu_active_ids.add(task.task_id)
                else:
                    self._cpu_active_ids.add(task.task_id)

                self.db.upsert_task(task)
                self._pool.submit(self._execute_task_worker, task.task_id, chosen_device)
                dispatched_count += 1

            # Record telemetry sample
            all_tasks = self.db.list_tasks(limit=300)
            counts = {"QUEUED": 0, "RUNNING": 0, "COMPLETED": 0, "FAILED": 0, "CANCELLED": 0}
            completed_latencies: List[float] = []
            for t in all_tasks:
                counts[t.status.value] = counts.get(t.status.value, 0) + 1
                if t.status == TaskStatus.COMPLETED and t.turnaround_time_ms is not None:
                    completed_latencies.append(t.turnaround_time_ms)

            avg_lat = (
                sum(completed_latencies) / len(completed_latencies)
                if completed_latencies
                else 0.0
            )
            uptime_sec = max(1.0, now - self._start_time)
            throughput_tps = counts["COMPLETED"] / uptime_sec
            self.telemetry.record(snap, counts, avg_lat, throughput_tps)

        if dispatched_count > 0:
            self._emit_live_update()
        return dispatched_count

    def _execute_task_worker(self, task_id: str, device: DeviceType) -> None:
        with self._lock:
            task = self._running_tasks.get(task_id)
        if task is None:
            return

        try:
            exec_res = self.executor.execute(task, device)
            done_time = time.time()
            with self._lock:
                self._running_tasks.pop(task_id, None)
                self._cpu_active_ids.discard(task_id)
                self._gpu_active_ids.discard(task_id)

                task.status = TaskStatus.COMPLETED
                task.completion_time = done_time
                task.execution_mode = exec_res["execution_mode"]
                task.actual_h2d_time_ms = exec_res["h2d_time_ms"]
                task.actual_compute_time_ms = exec_res["compute_time_ms"]
                task.actual_d2h_time_ms = exec_res["d2h_time_ms"]
                task.actual_execution_time_ms = exec_res["total_time_ms"]
                task.turnaround_time_ms = round(
                    max(0.0, (done_time - task.arrival_time) * 1000.0), 2
                )
                task.deadline_met = task.turnaround_time_ms <= task.deadline_ms
                task.result_summary = exec_res["result_summary"]
                self.db.upsert_task(task)
        except Exception as exc:
            logger.exception("Task %s failed on %s: %s", task_id, device.value, exc)
            done_time = time.time()
            with self._lock:
                self._running_tasks.pop(task_id, None)
                self._cpu_active_ids.discard(task_id)
                self._gpu_active_ids.discard(task_id)

                task.status = TaskStatus.FAILED
                task.completion_time = done_time
                task.execution_mode = (
                    ExecutionMode.REAL_CUDA if device == DeviceType.GPU else ExecutionMode.REAL_CPU
                )
                task.error_message = str(exc)
                task.turnaround_time_ms = round(
                    max(0.0, (done_time - task.arrival_time) * 1000.0), 2
                )
                task.deadline_met = False
                self.db.upsert_task(task)

        self._wakeup.set()
        self._emit_live_update()

    def _emit_live_update(self) -> None:
        if self.on_update_callback is None:
            return
        try:
            self.on_update_callback({"type": "state_update", "status": self.get_status()})
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            tasks = self.db.list_tasks(limit=250)
            counts = {"QUEUED": 0, "RUNNING": 0, "COMPLETED": 0, "FAILED": 0, "CANCELLED": 0}
            latencies: List[float] = []
            for t in tasks:
                counts[t.status.value] = counts.get(t.status.value, 0) + 1
                if t.status == TaskStatus.COMPLETED and t.turnaround_time_ms is not None:
                    latencies.append(t.turnaround_time_ms)

            avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
            uptime = max(1.0, time.time() - self._start_time)
            throughput = round(counts["COMPLETED"] / uptime, 3)

            snap = self.resource_manager.get_snapshot(
                cpu_active_tasks=len(self._cpu_active_ids),
                gpu_active_tasks=len(self._gpu_active_ids),
                queued_tasks=len(self._queued_tasks),
                active_gpu_task_ids=list(self._gpu_active_ids),
            )

            return {
                "running": bool(self._worker_thread and self._worker_thread.is_alive()),
                "scheduling_cycles": self._scheduling_cycles,
                "last_tick_time": self._last_tick_time,
                "counts": counts,
                "total_tasks": len(tasks),
                "avg_latency_ms": avg_latency,
                "throughput_tps": throughput,
                "cpu_active_ids": list(self._cpu_active_ids),
                "gpu_active_ids": list(self._gpu_active_ids),
                "config": self.config.to_dict(),
                "resources": snap,
            }
