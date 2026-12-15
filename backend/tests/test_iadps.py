"""Comprehensive unit and integration tests for IADPS backend."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import SchedulerConfig
from app.core.schemas import (
    AlgorithmName,
    DeviceType,
    ExperimentRunRequest,
    PriorityLabel,
    ServiceClass,
    TaskStatus,
    TaskSubmitRequest,
    WorkloadType,
)
from app.database.db import DatabaseManager
from app.evaluation.evaluator import ExperimentEvaluator
from app.execution.real_executor import RealTaskExecutor
from app.main import app
from app.ml.predictor import MLPredictionEngine
from app.resources.resource_manager import ResourceManager
from app.scheduler.allocator import InterfaceAwareAllocator
from app.scheduler.priority_engine import DynamicPriorityEngine
from app.workload.characterizer import WorkloadCharacterizer
from app.workload.generator import WorkloadGenerator


def test_workload_characterization_and_generation():
    gen = WorkloadGenerator()
    batch = gen.generate_batch(count=12, seed=123, include_memory_stress=True)
    assert len(batch) == 12

    char = WorkloadCharacterizer()
    t = char.characterize(batch[0])
    assert t.task_id.startswith("TSK-")
    assert t.memory_mb > 0
    assert t.data_transfer_mb >= 0
    assert t.target_latency_ms > 0
    assert t.status == TaskStatus.QUEUED


def test_dynamic_priority_aging_and_starvation_prevention():
    char = WorkloadCharacterizer()
    engine = DynamicPriorityEngine()
    cfg = SchedulerConfig(
        aging_rate_per_sec=5.0,
        max_aging_boost=30.0,
        max_wait_threshold_sec=8.0,
        starvation_boost=25.0,
    )

    low_task = char.characterize(
        TaskSubmitRequest(
            name="bg-low",
            workload_type=WorkloadType.BACKGROUND_ANALYTICS,
            service_class=ServiceClass.BACKGROUND,
            deadline_ms=10000.0,
            input_size=256,
            batch_size=16,
        ),
        arrival_time=100.0,
    )
    low_task.predicted_priority_class = PriorityLabel.LOW
    low_task.priority_confidence = 0.9
    low_task.predicted_latency_sensitive = 0
    low_task.predicted_cpu_time_ms = 20.0

    # At t=100 (0s wait)
    engine.compute_priority(low_task, cfg, now=100.0)
    score_t0 = low_task.dynamic_priority_score
    assert low_task.aging_boost == 0.0
    assert low_task.starvation_protected is False

    # At t=104 (4s wait -> aging active, not yet at max_wait_threshold)
    engine.compute_priority(low_task, cfg, now=104.0)
    score_t4 = low_task.dynamic_priority_score
    assert score_t4 > score_t0
    assert low_task.starvation_protected is False

    # At t=110 (10s wait -> beyond max_wait_threshold=8s -> starvation protected!)
    engine.compute_priority(low_task, cfg, now=110.0)
    score_t10 = low_task.dynamic_priority_score
    assert low_task.starvation_protected is True
    assert score_t10 > score_t4
    assert len(low_task.priority_history) >= 3


def test_deadline_critical_guard_prevents_unfair_bypass():
    char = WorkloadCharacterizer()
    engine = DynamicPriorityEngine()
    cfg = SchedulerConfig(
        aging_rate_per_sec=4.0,
        max_aging_boost=40.0,
        max_wait_threshold_sec=20.0,
        deadline_critical_guard_ms=300.0,
    )

    # Fresh urgent realtime task
    urgent = char.characterize(
        TaskSubmitRequest(
            name="rt-urgent",
            workload_type=WorkloadType.AI_INFERENCE,
            service_class=ServiceClass.REALTIME,
            deadline_ms=120.0,
        ),
        arrival_time=103.0,
    )
    urgent.predicted_priority_class = PriorityLabel.HIGH
    urgent.priority_confidence = 0.95
    urgent.predicted_latency_sensitive = 1
    urgent.latency_sensitivity_confidence = 0.95
    urgent.predicted_gpu_time_ms = 12.0

    # Moderately waiting low-priority task (3s < 20s max_wait)
    bg = char.characterize(
        TaskSubmitRequest(
            name="bg-task",
            workload_type=WorkloadType.BACKGROUND_ANALYTICS,
            service_class=ServiceClass.BACKGROUND,
            deadline_ms=8000.0,
        ),
        arrival_time=100.0,
    )
    bg.predicted_priority_class = PriorityLabel.LOW
    bg.priority_confidence = 0.9
    bg.predicted_latency_sensitive = 0
    bg.predicted_cpu_time_ms = 15.0

    engine.compute_priority(urgent, cfg, now=103.0)
    engine.compute_priority(bg, cfg, now=103.0)
    assert urgent.dynamic_priority_score > bg.dynamic_priority_score


def test_interface_aware_allocator_cpu_gpu_and_vram_fallback():
    char = WorkloadCharacterizer()
    alloc = InterfaceAwareAllocator()
    cfg = SchedulerConfig(gpu_memory_safety_margin_mb=512.0)

    # Case 1: GPU faster & VRAM sufficient -> GPU
    t_gpu = char.characterize(
        TaskSubmitRequest(
            workload_type=WorkloadType.MATRIX_COMPUTE,
            input_size=1024,
            batch_size=32,
            memory_mb=256.0,
            data_transfer_mb=8.0,
        )
    )
    t_gpu.predicted_cpu_time_ms = 120.0
    t_gpu.predicted_gpu_time_ms = 12.0

    snap_ok = {
        "summary": {
            "cpu_utilization_pct": 30.0,
            "gpu_utilization_pct": 15.0,
            "gpu_memory_free_mb": 16000.0,
            "cuda_available": True,
            "gpu_name": "Test RTX",
        },
        "scheduler_load": {"cpu_active_tasks": 0, "gpu_active_tasks": 0},
    }
    dec1 = alloc.select_device(t_gpu, snap_ok, cfg)
    assert dec1.device == DeviceType.GPU
    assert dec1.gpu_feasible is True

    # Case 2: Memory exceeds free VRAM -> CPU fallback
    t_oom = char.characterize(
        TaskSubmitRequest(
            workload_type=WorkloadType.AI_TRAINING,
            input_size=1024,
            batch_size=32,
            memory_mb=20000.0,
        )
    )
    t_oom.predicted_cpu_time_ms = 200.0
    t_oom.predicted_gpu_time_ms = 25.0
    dec2 = alloc.select_device(t_oom, snap_ok, cfg)
    assert dec2.device == DeviceType.CPU
    assert dec2.gpu_feasible is False
    assert "VRAM" in dec2.reason

    # Case 3: Small payload where PCIe transfer makes GPU slower than CPU -> CPU
    t_small = char.characterize(
        TaskSubmitRequest(
            workload_type=WorkloadType.BACKGROUND_ANALYTICS,
            input_size=64,
            batch_size=2,
            memory_mb=16.0,
            data_transfer_mb=24.0,
        )
    )
    t_small.predicted_cpu_time_ms = 1.8
    t_small.predicted_gpu_time_ms = 1.5
    dec3 = alloc.select_device(t_small, snap_ok, cfg)
    assert dec3.device == DeviceType.CPU

    # Case 4: CUDA unavailable -> CPU fallback
    snap_no_gpu = {
        "summary": {
            "cpu_utilization_pct": 20.0,
            "gpu_utilization_pct": None,
            "gpu_memory_free_mb": None,
            "cuda_available": False,
            "gpu_name": None,
        },
        "scheduler_load": {"cpu_active_tasks": 0, "gpu_active_tasks": 0},
    }
    dec4 = alloc.select_device(t_gpu, snap_no_gpu, cfg)
    assert dec4.device == DeviceType.CPU
    assert dec4.gpu_feasible is False


def test_real_cpu_and_optional_cuda_execution():
    char = WorkloadCharacterizer()
    executor = RealTaskExecutor()
    t = char.characterize(
        TaskSubmitRequest(
            workload_type=WorkloadType.MATRIX_COMPUTE,
            input_size=256,
            batch_size=8,
            iterations=2,
        )
    )

    cpu_res = executor.execute(t, DeviceType.CPU)
    assert cpu_res["total_time_ms"] > 0
    assert cpu_res["result_summary"]["cuda_verified"] is False

    if executor.cuda_ready():
        gpu_res = executor.execute(t, DeviceType.GPU)
        assert gpu_res["total_time_ms"] > 0
        assert gpu_res["compute_time_ms"] > 0
        assert gpu_res["result_summary"]["cuda_verified"] is True


def test_ml_prediction_engine():
    engine = MLPredictionEngine()
    char = WorkloadCharacterizer()
    res_mgr = ResourceManager()
    t = char.characterize(
        TaskSubmitRequest(
            workload_type=WorkloadType.AI_INFERENCE,
            input_size=512,
            batch_size=32,
            deadline_ms=120.0,
            service_class=ServiceClass.REALTIME,
        )
    )
    snap = res_mgr.get_snapshot()
    pred = engine.predict_for_task(t, snap)
    assert pred.predicted_cpu_time_ms is not None and pred.predicted_cpu_time_ms > 0
    assert pred.predicted_gpu_time_ms is not None and pred.predicted_gpu_time_ms > 0
    assert pred.predicted_priority_class in (PriorityLabel.HIGH, PriorityLabel.MEDIUM, PriorityLabel.LOW)
    assert pred.predicted_latency_sensitive in (0, 1)
    assert 0.0 <= (pred.priority_confidence or 0.0) <= 1.0


def test_five_policy_experiment_and_csv_export():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = DatabaseManager(db_path=Path(tmpdir) / "test.db")
        res_mgr = ResourceManager()
        ml = MLPredictionEngine()
        evaluator = ExperimentEvaluator(db=db, resource_manager=res_mgr, ml_engine=ml)
        cfg = SchedulerConfig()

        exp = evaluator.run_experiment(
            ExperimentRunRequest(
                workload_size=25,
                seed=77,
                mode="simulated",
                simulate_gpu_available=True,
                simulated_gpu_vram_mb=8192.0,
            ),
            cfg,
        )
        assert exp["mode"] == "SIMULATED"
        assert len(exp["results"]) == 5
        algos = {r["algorithm"] for r in exp["results"]}
        assert algos == {a.value for a in AlgorithmName}

        csv_str = evaluator.build_csv_string([exp])
        assert "FCFS" in csv_str
        assert "IADPS" in csv_str
        assert "SIMULATED" in csv_str


def test_fastapi_endpoints_integration():
    with tempfile.TemporaryDirectory() as tmpdir:
        os.environ["IADPS_DB_PATH"] = str(Path(tmpdir) / "api_test.db")
        with TestClient(app) as client:
            r_health = client.get("/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_gpu = client.get("/api/system/gpu")
            assert r_gpu.status_code == 200
            assert "cuda_available" in r_gpu.json()

            r_res = client.get("/api/system/resources")
            assert r_res.status_code == 200
            assert "cpu" in r_res.json()

            # Submit task -> automatically predicted & scheduled
            r_sub = client.post(
                "/api/tasks",
                json={
                    "name": "api-test-matmul",
                    "workload_type": "matrix_compute",
                    "input_size": 256,
                    "batch_size": 16,
                    "deadline_ms": 500.0,
                    "service_class": "interactive",
                    "iterations": 2,
                },
            )
            assert r_sub.status_code == 200
            task_id = r_sub.json()["task"]["task_id"]

            # Wait briefly for automatic execution
            for _ in range(30):
                r_get = client.get(f"/api/tasks/{task_id}")
                if r_get.json()["task"]["status"] in ("COMPLETED", "FAILED"):
                    break
                time.sleep(0.15)

            final_task = client.get(f"/api/tasks/{task_id}").json()["task"]
            assert final_task["status"] == "COMPLETED"
            assert final_task["selected_device"] in ("CPU", "GPU")
            assert final_task["scheduling_decision_reason"]

            r_pred = client.get(f"/api/predictions/{task_id}")
            assert r_pred.status_code == 200
            assert r_pred.json()["predicted_priority_class"] in ("High", "Medium", "Low")

            r_sched = client.post("/api/scheduler/run")
            assert r_sched.status_code == 200

            r_sched_status = client.get("/api/scheduler/status")
            assert r_sched_status.status_code == 200

            r_exp = client.post(
                "/api/experiments/run",
                json={"workload_size": 15, "seed": 42, "mode": "simulated"},
            )
            assert r_exp.status_code == 200
            exp_id = r_exp.json()["experiment"]["experiment_id"]

            r_cmp = client.get(f"/api/experiments/compare?experiment_id={exp_id}")
            assert r_cmp.status_code == 200
            assert len(r_cmp.json()["experiment"]["results"]) == 5

            r_csv = client.get(f"/api/experiments/export?experiment_id={exp_id}")
            assert r_csv.status_code == 200
            assert "IADPS" in r_csv.text

            # Verify Mathematical Decision Engine endpoint & formula exactness
            r_calc = client.get(f"/api/tasks/{task_id}/calculation")
            assert r_calc.status_code == 200
            calc = r_calc.json()
            bd = calc["math_breakdown"]
            assert bd is not None
            pd = bd["priority_and_deadline"]
            ra = bd["resource_allocation"]
            ml_bd = bd["ml"]
            assert "priority_probabilities" in ml_bd
            contrib = pd["weighted_contributions"]
            reconstructed = (
                contrib["c_ml"]
                + contrib["c_urgency"]
                + contrib["c_latency"]
                + contrib["c_service"]
                + contrib["c_aging"]
            )
            assert abs(min(100.0, reconstructed) - pd["dynamic_priority_score"]) < 0.02
            assert ra["selected_device"] == final_task["selected_device"]
            assert ra["cpu"]["estimated_cpu_completion_ms"] == final_task["estimated_cpu_completion_ms"]
