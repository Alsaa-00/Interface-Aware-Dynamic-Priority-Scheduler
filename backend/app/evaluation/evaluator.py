"""Experimental evaluation service and CSV exporter."""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.core.config import RESULTS_DIR, SchedulerConfig, ensure_directories
from app.core.schemas import ExperimentRunRequest, TaskRecord
from app.database.db import DatabaseManager
from app.ml.predictor import MLPredictionEngine
from app.resources.resource_manager import ResourceManager
from app.scheduler.baselines import ComparativeBenchmarkRunner
from app.workload.characterizer import WorkloadCharacterizer
from app.workload.generator import WorkloadGenerator


class ExperimentEvaluator:
    """Runs reproducible comparative scheduling experiments, stores them in SQLite, and exports CSV."""

    def __init__(
        self,
        db: DatabaseManager,
        resource_manager: ResourceManager,
        ml_engine: MLPredictionEngine,
    ) -> None:
        self.db = db
        self.resource_manager = resource_manager
        self.ml_engine = ml_engine
        self.generator = WorkloadGenerator()
        self.characterizer = WorkloadCharacterizer()
        self.runner = ComparativeBenchmarkRunner()

    def run_experiment(
        self, req: ExperimentRunRequest, config: SchedulerConfig
    ) -> Dict[str, Any]:
        ensure_directories()
        exp_id = f"EXP-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc).isoformat()

        snap = self.resource_manager.get_snapshot()
        summary = snap["summary"]
        real_cuda_avail = bool(summary.get("cuda_available"))

        if req.simulate_gpu_available is not None:
            gpu_available = bool(req.simulate_gpu_available)
        else:
            gpu_available = real_cuda_avail

        gpu_vram_mb = (
            float(summary["gpu_memory_free_mb"] or summary["gpu_memory_total_mb"])
            if (req.mode == "real_subset" and real_cuda_avail and summary.get("gpu_memory_total_mb"))
            else float(req.simulated_gpu_vram_mb)
        )

        # Generate identical reproducible workload
        requests = self.generator.generate_batch(
            count=req.workload_size,
            seed=req.seed,
            include_gpu_heavy=True,
            include_memory_stress=True,
            simulate_only=(req.mode == "simulated"),
        )
        base_tasks: List[TaskRecord] = []
        for idx, treq in enumerate(requests):
            t = self.characterizer.characterize(treq, arrival_time=idx * 0.012)
            t = self.ml_engine.predict_for_task(t, snap)
            base_tasks.append(t)

        results: List[Dict[str, Any]] = []
        for algo in req.algorithms:
            algo_metrics = self.runner.run_policy(
                algorithm=algo,
                base_tasks=base_tasks,
                config=config,
                gpu_available=gpu_available,
                gpu_vram_mb=gpu_vram_mb,
                mode=req.mode,
            )
            results.append(algo_metrics)

        mode_label = "SIMULATED" if req.mode == "simulated" else "REAL_HARDWARE"
        record = {
            "experiment_id": exp_id,
            "created_at": created_at,
            "mode": mode_label,
            "seed": req.seed,
            "workload_size": req.workload_size,
            "hardware_config": {
                "cpu_cores": snap["cpu"]["logical_cores"],
                "real_cuda_available": real_cuda_avail,
                "experiment_gpu_enabled": gpu_available,
                "gpu_name": summary.get("gpu_name") or ("Simulated GPU" if gpu_available else "CPU-Only"),
                "gpu_vram_mb": gpu_vram_mb,
            },
            "model_version": self.ml_engine.metadata.get("model_version", "unknown"),
            "results": results,
            "notes": req.notes
            or (
                "Simulated discrete-event benchmark across identical workload."
                if mode_label == "SIMULATED"
                else "Real CPU/CUDA hardware subset execution."
            ),
        }

        self.db.save_experiment(record)
        self._write_csv_file(record)
        return record

    def _write_csv_file(self, experiment: Dict[str, Any]) -> str:
        csv_path = RESULTS_DIR / f"{experiment['experiment_id']}.csv"
        csv_text = self.build_csv_string([experiment])
        csv_path.write_text(csv_text, encoding="utf-8")
        return str(csv_path)

    def build_csv_string(self, experiments: List[Dict[str, Any]]) -> str:
        output = io.StringIO()
        fieldnames = [
            "experiment_id",
            "created_at",
            "mode",
            "seed",
            "workload_size",
            "gpu_name",
            "model_version",
            "algorithm",
            "tasks_completed",
            "cpu_tasks",
            "gpu_tasks",
            "avg_execution_time_ms",
            "avg_waiting_time_ms",
            "avg_turnaround_time_ms",
            "avg_response_time_ms",
            "p95_latency_ms",
            "p99_latency_ms",
            "deadline_misses",
            "deadline_miss_ratio_pct",
            "throughput_tps",
            "makespan_ms",
            "cpu_utilization_pct",
            "gpu_utilization_pct",
            "avg_gpu_memory_used_mb",
            "avg_transfer_overhead_ms",
            "transfer_overhead_pct",
            "avg_scheduling_overhead_ms",
            "fairness_index",
            "starvation_rate_pct",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for exp in experiments:
            hw = exp.get("hardware_config", {})
            for res in exp.get("results", []):
                row = {
                    "experiment_id": exp["experiment_id"],
                    "created_at": exp["created_at"],
                    "mode": exp["mode"],
                    "seed": exp["seed"],
                    "workload_size": exp["workload_size"],
                    "gpu_name": hw.get("gpu_name", ""),
                    "model_version": exp.get("model_version", ""),
                }
                for key in fieldnames[7:]:
                    row[key] = res.get(key, "")
                writer.writerow(row)
        return output.getvalue()
