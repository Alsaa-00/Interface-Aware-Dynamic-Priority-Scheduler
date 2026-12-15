"""FastAPI REST endpoints for IADPS."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from app.core.schemas import (
    ExperimentRunRequest,
    SchedulerConfigUpdate,
    TaskSubmitRequest,
    WorkloadBatchRequest,
)
from app.workload.generator import WorkloadGenerator

router = APIRouter(prefix="/api", tags=["IADPS"])
_generator = WorkloadGenerator()


@router.get("/health")
def health_check(request: Request) -> Dict[str, Any]:
    state = request.app.state
    gpu_info = state.resource_manager.gpu_monitor.get_torch_cuda_info()
    return {
        "status": "ok",
        "service": "IADPS Dynamic Scheduling Framework",
        "scheduler_running": state.scheduler.get_status()["running"],
        "ml_model_trained": state.ml_engine.is_trained,
        "ml_model_version": state.ml_engine.metadata.get("model_version"),
        "cuda_available": gpu_info["cuda_available"],
        "torch_version": gpu_info["torch_version"],
    }


@router.get("/system/gpu")
def get_gpu_status(request: Request) -> Dict[str, Any]:
    gpu_status = request.app.state.resource_manager.gpu_monitor.get_gpu_status()
    sched_status = request.app.state.scheduler.get_status()
    gpu_status["active_gpu_task_ids"] = sched_status["gpu_active_ids"]
    return gpu_status


@router.get("/system/resources")
def get_system_resources(request: Request) -> Dict[str, Any]:
    sched = request.app.state.scheduler.get_status()
    return sched["resources"]


@router.get("/telemetry/history")
def get_telemetry_history(
    request: Request, limit: int = Query(default=60, ge=5, le=200)
) -> Dict[str, Any]:
    return {"points": request.app.state.telemetry.history(limit=limit)}


@router.post("/tasks")
def submit_task(req: TaskSubmitRequest, request: Request) -> Dict[str, Any]:
    task = request.app.state.scheduler.submit_task(req)
    return {"task": task.model_dump()}


@router.post("/tasks/generate")
def generate_and_submit_tasks(
    req: WorkloadBatchRequest, request: Request
) -> Dict[str, Any]:
    batch = _generator.generate_batch(
        count=req.count,
        seed=req.seed,
        include_gpu_heavy=req.include_gpu_heavy,
        include_memory_stress=req.include_memory_stress,
        simulate_only=req.simulate_only,
    )
    created = [request.app.state.scheduler.submit_task(item).model_dump() for item in batch]
    return {"submitted_count": len(created), "tasks": created}


@router.get("/tasks")
def list_tasks(
    request: Request,
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
) -> Dict[str, Any]:
    tasks = request.app.state.db.list_tasks(status=status, limit=limit)
    return {"count": len(tasks), "tasks": [t.model_dump() for t in tasks]}


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request) -> Dict[str, Any]:
    task = request.app.state.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    return {"task": task.model_dump()}


@router.get("/tasks/{task_id}/calculation")
def get_task_calculation(task_id: str, request: Request) -> Dict[str, Any]:
    task = request.app.state.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    return {
        "task_id": task.task_id,
        "status": task.status,
        "selected_device": task.selected_device,
        "execution_mode": task.execution_mode,
        "scheduling_decision_reason": task.scheduling_decision_reason,
        "dynamic_priority_score": task.dynamic_priority_score,
        "base_priority_score": task.base_priority_score,
        "aging_boost": task.aging_boost,
        "waiting_time_ms": task.waiting_time_ms,
        "starvation_protected": task.starvation_protected,
        "priority_history": task.priority_history,
        "math_breakdown": task.math_breakdown,
        "scheduler_config": request.app.state.scheduler.config.to_dict(),
    }


@router.post("/tasks/{task_id}/cancel")
def cancel_task(task_id: str, request: Request) -> Dict[str, Any]:
    task = request.app.state.scheduler.cancel_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    return {"task": task.model_dump()}


@router.post("/scheduler/run")
def run_scheduler_cycle(request: Request) -> Dict[str, Any]:
    return request.app.state.scheduler.trigger_schedule_cycle()


@router.get("/scheduler/status")
def get_scheduler_status(request: Request) -> Dict[str, Any]:
    return request.app.state.scheduler.get_status()


@router.put("/scheduler/config")
def update_scheduler_config(
    update: SchedulerConfigUpdate, request: Request
) -> Dict[str, Any]:
    updated = request.app.state.scheduler.update_config(update)
    return {"config": updated}


@router.get("/predictions/{task_id}")
def get_task_prediction(task_id: str, request: Request) -> Dict[str, Any]:
    task = request.app.state.db.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    cpu_err = (
        round(abs(task.actual_execution_time_ms - task.predicted_cpu_time_ms), 3)
        if (
            task.actual_execution_time_ms is not None
            and task.predicted_cpu_time_ms is not None
            and task.selected_device
            and task.selected_device.value == "CPU"
        )
        else None
    )
    gpu_err = (
        round(abs(task.actual_execution_time_ms - task.predicted_gpu_time_ms), 3)
        if (
            task.actual_execution_time_ms is not None
            and task.predicted_gpu_time_ms is not None
            and task.selected_device
            and task.selected_device.value == "GPU"
        )
        else None
    )
    return {
        "task_id": task.task_id,
        "workload_type": task.workload_type,
        "predicted_cpu_time_ms": task.predicted_cpu_time_ms,
        "predicted_gpu_time_ms": task.predicted_gpu_time_ms,
        "predicted_latency_ms": task.predicted_latency_ms,
        "predicted_priority_class": task.predicted_priority_class,
        "priority_confidence": task.priority_confidence,
        "priority_probabilities": task.priority_probabilities,
        "predicted_latency_sensitive": task.predicted_latency_sensitive,
        "latency_sensitivity_confidence": task.latency_sensitivity_confidence,
        "selected_device": task.selected_device,
        "actual_execution_time_ms": task.actual_execution_time_ms,
        "prediction_error_ms": gpu_err if gpu_err is not None else cpu_err,
        "model_version": request.app.state.ml_engine.metadata.get("model_version"),
    }


@router.get("/ml/status")
def get_ml_status(request: Request) -> Dict[str, Any]:
    return request.app.state.ml_engine.get_status()


@router.post("/ml/retrain")
def retrain_ml_models(
    request: Request, seed: int = Query(default=42, ge=0, le=999999)
) -> Dict[str, Any]:
    meta = request.app.state.ml_engine.retrain(seed=seed, collect_if_missing=True)
    return meta


@router.get("/experiments")
def list_experiments(
    request: Request, limit: int = Query(default=50, ge=1, le=200)
) -> Dict[str, Any]:
    experiments = request.app.state.db.list_experiments(limit=limit)
    return {"count": len(experiments), "experiments": experiments}


@router.post("/experiments/run")
def run_experiment(req: ExperimentRunRequest, request: Request) -> Dict[str, Any]:
    exp = request.app.state.evaluator.run_experiment(
        req=req, config=request.app.state.scheduler.config
    )
    return {"experiment": exp}


@router.get("/experiments/compare")
def compare_latest_experiment(
    request: Request, experiment_id: Optional[str] = Query(default=None)
) -> Dict[str, Any]:
    if experiment_id:
        exp = request.app.state.db.get_experiment(experiment_id)
        if not exp:
            raise HTTPException(
                status_code=404, detail=f"Experiment {experiment_id} not found."
            )
        return {"experiment": exp}
    experiments = request.app.state.db.list_experiments(limit=1)
    if not experiments:
        return {"experiment": None}
    return {"experiment": experiments[0]}


@router.get("/experiments/export")
def export_experiments_csv(
    request: Request, experiment_id: Optional[str] = Query(default=None)
) -> PlainTextResponse:
    if experiment_id:
        exp = request.app.state.db.get_experiment(experiment_id)
        if not exp:
            raise HTTPException(
                status_code=404, detail=f"Experiment {experiment_id} not found."
            )
        exps = [exp]
        filename = f"{experiment_id}.csv"
    else:
        exps = request.app.state.db.list_experiments(limit=100)
        filename = "iadps_experiments.csv"
    csv_text = request.app.state.evaluator.build_csv_string(exps)
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
