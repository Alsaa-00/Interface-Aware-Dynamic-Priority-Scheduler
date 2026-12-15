"""ML Prediction Engine wrapping CPU/GPU regressors and Priority/Latency classifiers."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import joblib

from app.core.schemas import PriorityLabel, TaskRecord, WorkloadType
from app.ml.features import (
    dataframe_from_feature_dicts,
    derive_latency_sensitivity,
    derive_priority_label,
    task_to_feature_dict,
)
from app.ml.trainer import (
    CPU_REGRESSOR_PATH,
    GPU_REGRESSOR_PATH,
    LATENCY_CLF_PATH,
    METADATA_PATH,
    PRIORITY_CLF_PATH,
    train_all_models,
)

logger = logging.getLogger(__name__)


class MLPredictionEngine:
    """Loads Random Forest models and produces execution-time & intelligent agent predictions."""

    def __init__(self) -> None:
        self.cpu_regressor = None
        self.gpu_regressor = None
        self.priority_agent = None
        self.latency_agent = None
        self.metadata: Dict[str, Any] = {}
        self.load_models()

    def load_models(self) -> None:
        self.cpu_regressor = (
            joblib.load(CPU_REGRESSOR_PATH) if CPU_REGRESSOR_PATH.exists() else None
        )
        self.gpu_regressor = (
            joblib.load(GPU_REGRESSOR_PATH) if GPU_REGRESSOR_PATH.exists() else None
        )
        self.priority_agent = (
            joblib.load(PRIORITY_CLF_PATH) if PRIORITY_CLF_PATH.exists() else None
        )
        self.latency_agent = (
            joblib.load(LATENCY_CLF_PATH) if LATENCY_CLF_PATH.exists() else None
        )
        if METADATA_PATH.exists():
            try:
                self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse ML metadata: %s", exc)
                self.metadata = {}
        else:
            self.metadata = {
                "model_version": "untrained-analytical-fallback",
                "training_status": "UNTRAINED",
                "models": {},
            }

    @property
    def is_trained(self) -> bool:
        return self.cpu_regressor is not None and self.priority_agent is not None

    def retrain(self, seed: int = 42, collect_if_missing: bool = True) -> Dict[str, Any]:
        meta = train_all_models(seed=seed, auto_collect_if_missing=collect_if_missing)
        self.load_models()
        return meta

    def get_status(self) -> Dict[str, Any]:
        return {
            "is_trained": self.is_trained,
            "gpu_regressor_loaded": self.gpu_regressor is not None,
            **self.metadata,
        }

    def _analytical_cpu_estimate_ms(self, task: TaskRecord) -> float:
        flops_proxy = max(0.05, task.compute_intensity * 100.0)
        base = 2.5 + flops_proxy * 18.0 + (task.input_size * task.batch_size) / 3000.0
        if task.workload_type == WorkloadType.AI_TRAINING:
            base *= 1.8
        return round(max(1.0, base), 3)

    def _analytical_gpu_estimate_ms(self, task: TaskRecord) -> float:
        flops_proxy = max(0.05, task.compute_intensity * 100.0)
        base = 1.2 + flops_proxy * 2.1 + (task.input_size * task.batch_size) / 45000.0
        if task.workload_type == WorkloadType.AI_TRAINING:
            base *= 1.4
        return round(max(0.5, base), 3)

    def predict_for_task(
        self, task: TaskRecord, resource_snapshot: Dict[str, Any]
    ) -> TaskRecord:
        """Populate ML execution-time predictions and classifier agent scores onto TaskRecord."""
        feat_dict = task_to_feature_dict(task, resource_snapshot)
        X = dataframe_from_feature_dicts([feat_dict])

        # CPU execution time prediction
        if self.cpu_regressor is not None:
            pred_cpu = max(0.5, float(self.cpu_regressor.predict(X)[0]))
        else:
            pred_cpu = self._analytical_cpu_estimate_ms(task)

        # GPU execution time prediction
        if not task.gpu_compatible:
            pred_gpu: Optional[float] = None
        elif self.gpu_regressor is not None:
            pred_gpu = max(0.2, float(self.gpu_regressor.predict(X)[0]))
        else:
            pred_gpu = self._analytical_gpu_estimate_ms(task)

        # Agent 1: Priority classifier (High, Medium, Low)
        prio_n_trees: Optional[int] = None
        prio_votes: Optional[Dict[str, int]] = None
        if self.priority_agent is not None:
            probs = self.priority_agent.predict_proba(X)[0]
            classes = [str(c) for c in self.priority_agent.classes_]
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
            best_idx = int(probs.argmax())
            pred_prio_str = classes[best_idx]
            prio_conf = round(float(probs[best_idx]), 4)
            rf_est = getattr(self.priority_agent, "named_steps", {}).get("rf")
            if rf_est is not None and hasattr(rf_est, "n_estimators"):
                prio_n_trees = int(rf_est.n_estimators)
                prio_votes = {
                    cls: int(round(float(p) * prio_n_trees))
                    for cls, p in zip(classes, probs)
                }
        else:
            best_exec = min(pred_cpu, pred_gpu) if pred_gpu is not None else pred_cpu
            pred_prio_str = derive_priority_label(
                task.deadline_ms, task.target_latency_ms, task.service_class.value, best_exec
            )
            prio_conf = 0.65
            prob_map = {"High": 0.33, "Medium": 0.34, "Low": 0.33}
            prob_map[pred_prio_str] = 0.65

        # Agent 2: Latency sensitivity classifier (1 = Sensitive, 0 = Non-sensitive)
        lat_n_trees: Optional[int] = None
        lat_votes: Optional[Dict[str, int]] = None
        if self.latency_agent is not None:
            l_probs = self.latency_agent.predict_proba(X)[0]
            l_classes = [int(c) for c in self.latency_agent.classes_]
            if 1 in l_classes:
                sens_prob = float(l_probs[l_classes.index(1)])
            else:
                sens_prob = 0.0
            pred_lat_sens = 1 if sens_prob >= 0.5 else 0
            lat_conf = round(max(sens_prob, 1.0 - sens_prob), 4)
            rf_lat = getattr(self.latency_agent, "named_steps", {}).get("rf")
            if rf_lat is not None and hasattr(rf_lat, "n_estimators"):
                lat_n_trees = int(rf_lat.n_estimators)
                lat_votes = {
                    ("Sensitive" if int(c) == 1 else "Non-sensitive"): int(
                        round(float(p) * lat_n_trees)
                    )
                    for c, p in zip(l_classes, l_probs)
                }
        else:
            pred_lat_sens = derive_latency_sensitivity(
                task.deadline_ms,
                task.target_latency_ms,
                task.service_class.value,
                task.workload_type.value,
            )
            lat_conf = 0.65

        best_pred = min(pred_cpu, pred_gpu) if pred_gpu is not None else pred_cpu

        task.predicted_cpu_time_ms = round(pred_cpu, 3)
        task.predicted_gpu_time_ms = round(pred_gpu, 3) if pred_gpu is not None else None
        task.predicted_latency_ms = round(best_pred, 3)
        task.predicted_priority_class = PriorityLabel(pred_prio_str)
        task.priority_confidence = prio_conf
        task.priority_probabilities = prob_map
        task.predicted_latency_sensitive = pred_lat_sens
        task.latency_sensitivity_confidence = lat_conf

        breakdown = dict(task.math_breakdown or {})
        breakdown["ml"] = {
            "model_version": self.metadata.get("model_version", "untrained-analytical-fallback"),
            "is_trained_rf": self.is_trained,
            "gpu_regressor_loaded": self.gpu_regressor is not None,
            "priority_n_estimators": prio_n_trees,
            "priority_votes": prio_votes,
            "priority_probabilities": prob_map,
            "latency_n_estimators": lat_n_trees,
            "latency_votes": lat_votes,
        }
        task.math_breakdown = breakdown
        return task
