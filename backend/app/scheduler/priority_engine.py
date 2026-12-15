"""Dynamic priority calculation with priority aging and starvation prevention."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Dict

from app.core.config import SchedulerConfig
from app.core.schemas import PriorityLabel, ServiceClass, TaskRecord


class DynamicPriorityEngine:
    """Computes normalized dynamic priority scores with aging and deadline-critical protection."""

    _ML_PRIORITY_BASE: Dict[PriorityLabel, float] = {
        PriorityLabel.HIGH: 1.0,
        PriorityLabel.MEDIUM: 0.58,
        PriorityLabel.LOW: 0.22,
    }

    _SERVICE_CLASS_BASE: Dict[ServiceClass, float] = {
        ServiceClass.REALTIME: 1.0,
        ServiceClass.INTERACTIVE: 0.72,
        ServiceClass.BATCH: 0.38,
        ServiceClass.BACKGROUND: 0.15,
    }

    def compute_priority(
        self,
        task: TaskRecord,
        config: SchedulerConfig,
        now: float | None = None,
        record_history: bool = True,
    ) -> TaskRecord:
        current_time = now if now is not None else time.time()
        wait_sec = max(0.0, current_time - task.arrival_time)
        wait_ms = wait_sec * 1000.0

        # 1. ML-predicted priority component [0..1]
        ml_label = task.predicted_priority_class or PriorityLabel.MEDIUM
        ml_conf = task.priority_confidence if task.priority_confidence is not None else 0.7
        ml_component = self._ML_PRIORITY_BASE[ml_label] * (0.75 + 0.25 * ml_conf)

        # 2. Deadline urgency component [0..1]
        expected_exec_ms = min(
            [v for v in (task.predicted_cpu_time_ms, task.predicted_gpu_time_ms) if v is not None]
            or [25.0]
        )
        remaining_deadline_ms = task.deadline_ms - wait_ms
        raw_slack_ms = remaining_deadline_ms - expected_exec_ms
        if remaining_deadline_ms <= 0:
            slack_ms = raw_slack_ms
            deadline_ratio = expected_exec_ms / 1.0
            deadline_urgency = 1.0
        else:
            slack_ms = max(1.0, raw_slack_ms)
            # Smooth urgency curve: approaches 1.0 as slack shrinks relative to deadline
            deadline_ratio = expected_exec_ms / max(remaining_deadline_ms, 1.0)
            deadline_urgency = min(1.0, max(0.05, 1.0 - math.exp(-2.8 * deadline_ratio) + 0.25 / (1.0 + slack_ms / 150.0)))

        # 3. Latency sensitivity component [0..1]
        is_sensitive = task.predicted_latency_sensitive or 0
        lat_conf = (
            task.latency_sensitivity_confidence
            if task.latency_sensitivity_confidence is not None
            else 0.65
        )
        latency_component = (0.85 * lat_conf if is_sensitive == 1 else 0.2 * (1.0 - lat_conf * 0.5))

        # 4. Service class & category weight component [0..1]
        service_base = self._SERVICE_CLASS_BASE.get(task.service_class, 0.4)
        cat_weight = config.category_weights.get(task.workload_type.value, 1.0)
        service_component = min(1.0, service_base * cat_weight)

        # Normalize base weights
        w_sum = max(
            1e-6,
            config.w_ml_priority
            + config.w_deadline_urgency
            + config.w_latency_sensitivity
            + config.w_service_class,
        )
        w1 = 60.0 * (config.w_ml_priority / w_sum)
        w2 = 60.0 * (config.w_deadline_urgency / w_sum)
        w3 = 60.0 * (config.w_latency_sensitivity / w_sum)
        ws = 60.0 * (config.w_service_class / w_sum)

        c_ml = w1 * ml_component
        c_urgency = w2 * deadline_urgency
        c_latency = w3 * latency_component
        c_service = ws * service_component

        normalized_base = (
            config.w_ml_priority * ml_component
            + config.w_deadline_urgency * deadline_urgency
            + config.w_latency_sensitivity * latency_component
            + config.w_service_class * service_component
        ) / w_sum

        base_score = round(normalized_base * 60.0, 3)

        # 5. Priority aging + starvation protection
        raw_aging = wait_sec * config.aging_rate_per_sec
        aging_boost = min(raw_aging, config.max_aging_boost)
        starvation_protected = wait_sec >= config.max_wait_threshold_sec
        if starvation_protected:
            aging_boost = min(
                config.max_aging_boost + config.starvation_boost,
                aging_boost + config.starvation_boost,
            )

        # Guard: if a task is NOT starvation-protected yet and is low priority while
        # remaining deadline is very large, keep aging bounded below imminent deadline-critical ceiling
        is_deadline_critical = (
            remaining_deadline_ms <= config.deadline_critical_guard_ms
            or task.service_class == ServiceClass.REALTIME
        )
        guard_applied = bool(
            not starvation_protected and not is_deadline_critical and ml_label == PriorityLabel.LOW
        )
        if guard_applied:
            aging_boost = min(aging_boost, config.max_aging_boost * 0.75)

        unclamped_total = base_score + aging_boost
        total_score = round(min(100.0, unclamped_total), 3)

        if total_score >= 75.0:
            priority_tier = "Critical"
        elif total_score >= 55.0:
            priority_tier = "High"
        elif total_score >= 35.0:
            priority_tier = "Medium"
        else:
            priority_tier = "Low"

        task.waiting_time_ms = round(wait_ms, 2)
        task.base_priority_score = base_score
        task.aging_boost = round(aging_boost, 3)
        task.starvation_protected = starvation_protected
        task.dynamic_priority_score = total_score

        breakdown: Dict[str, Any] = dict(task.math_breakdown or {})
        breakdown["priority_and_deadline"] = {
            "evaluated_at_epoch": round(current_time, 3),
            "evaluated_at_iso": datetime.fromtimestamp(current_time, tz=timezone.utc).isoformat(),
            "arrival_time_epoch": round(task.arrival_time, 3),
            "wait_sec": round(wait_sec, 4),
            "wait_ms": round(wait_ms, 2),
            "deadline_ms": round(task.deadline_ms, 3),
            "expected_exec_ms": round(expected_exec_ms, 3),
            "remaining_deadline_ms": round(remaining_deadline_ms, 3),
            "raw_slack_ms": round(raw_slack_ms, 3),
            "slack_ms": round(slack_ms, 3),
            "deadline_ratio": round(deadline_ratio, 4),
            "deadline_urgency": round(deadline_urgency, 4),
            "ml_priority_label": ml_label.value,
            "ml_priority_base": round(self._ML_PRIORITY_BASE[ml_label], 4),
            "ml_confidence": round(ml_conf, 4),
            "ml_component": round(ml_component, 4),
            "latency_sensitive": int(is_sensitive),
            "latency_confidence": round(lat_conf, 4),
            "latency_component": round(latency_component, 4),
            "service_class": task.service_class.value,
            "service_base": round(service_base, 4),
            "category_weight": round(cat_weight, 4),
            "service_component": round(service_component, 4),
            "config_weights": {
                "w_ml_priority": round(config.w_ml_priority, 4),
                "w_deadline_urgency": round(config.w_deadline_urgency, 4),
                "w_latency_sensitivity": round(config.w_latency_sensitivity, 4),
                "w_service_class": round(config.w_service_class, 4),
                "w_sum": round(w_sum, 4),
            },
            "effective_weights": {
                "w1_ml": round(w1, 4),
                "w2_urgency": round(w2, 4),
                "w3_latency": round(w3, 4),
                "ws_service": round(ws, 4),
                "w4_aging": 1.0,
            },
            "weighted_contributions": {
                "c_ml": round(c_ml, 3),
                "c_urgency": round(c_urgency, 3),
                "c_latency": round(c_latency, 3),
                "c_service": round(c_service, 3),
                "c_aging": round(aging_boost, 3),
            },
            "base_priority_score": base_score,
            "aging_rate_per_sec": round(config.aging_rate_per_sec, 3),
            "max_aging_boost": round(config.max_aging_boost, 3),
            "max_wait_threshold_sec": round(config.max_wait_threshold_sec, 3),
            "starvation_boost": round(config.starvation_boost, 3),
            "deadline_critical_guard_ms": round(config.deadline_critical_guard_ms, 3),
            "raw_aging": round(raw_aging, 3),
            "aging_boost": round(aging_boost, 3),
            "starvation_protected": starvation_protected,
            "is_deadline_critical": is_deadline_critical,
            "guard_applied": guard_applied,
            "unclamped_total": round(unclamped_total, 3),
            "dynamic_priority_score": total_score,
            "priority_tier": priority_tier,
        }
        task.math_breakdown = breakdown

        if record_history:
            should_append = (
                not task.priority_history
                or abs(task.priority_history[-1]["score"] - total_score) >= 0.4
                or (wait_ms - task.priority_history[-1]["wait_ms"]) >= 1000.0
            )
            if should_append:
                task.priority_history.append(
                    {
                        "timestamp": round(current_time, 3),
                        "wait_ms": round(wait_ms, 1),
                        "base_score": base_score,
                        "aging_boost": round(aging_boost, 2),
                        "score": total_score,
                        "starvation_protected": starvation_protected,
                    }
                )
                if len(task.priority_history) > 40:
                    task.priority_history = task.priority_history[-40:]

        return task
