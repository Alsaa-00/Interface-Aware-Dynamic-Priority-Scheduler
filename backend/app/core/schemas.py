"""Pydantic schemas and domain enums for IADPS."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class WorkloadType(str, Enum):
    AI_INFERENCE = "ai_inference"
    AI_TRAINING = "ai_training"
    BACKGROUND_ANALYTICS = "background_analytics"
    MATRIX_COMPUTE = "matrix_compute"
    CPU_BOUND_CONTROL = "cpu_bound_control"


class ServiceClass(str, Enum):
    REALTIME = "realtime"
    INTERACTIVE = "interactive"
    BATCH = "batch"
    BACKGROUND = "background"


class TaskStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DeviceType(str, Enum):
    CPU = "CPU"
    GPU = "GPU"


class ExecutionMode(str, Enum):
    REAL_CUDA = "REAL_CUDA"
    REAL_CPU = "REAL_CPU"
    SIMULATED = "SIMULATED"


class PriorityLabel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class AlgorithmName(str, Enum):
    FCFS = "FCFS"
    ROUND_ROBIN = "Round Robin"
    STATIC_PRIORITY = "Static Priority"
    SJF = "SJF"
    IADPS = "IADPS"


class TaskSubmitRequest(BaseModel):
    """User-submitted task payload (never requires manual priority or CPU/GPU selection)."""

    name: Optional[str] = Field(default=None, max_length=120)
    workload_type: WorkloadType = WorkloadType.AI_INFERENCE
    input_size: int = Field(default=1024, ge=16, le=16384)
    batch_size: int = Field(default=32, ge=1, le=2048)
    memory_mb: Optional[float] = Field(default=None, ge=1.0, le=65536.0)
    deadline_ms: float = Field(default=500.0, ge=5.0, le=600000.0)
    target_latency_ms: Optional[float] = Field(default=None, ge=1.0, le=600000.0)
    service_class: ServiceClass = ServiceClass.INTERACTIVE
    cpu_compatible: bool = True
    gpu_compatible: Optional[bool] = None
    data_transfer_mb: Optional[float] = Field(default=None, ge=0.0, le=32768.0)
    iterations: int = Field(default=1, ge=1, le=200)
    simulate_only: bool = False


class WorkloadBatchRequest(BaseModel):
    """Request to generate and submit a mixed batch of tasks."""

    count: int = Field(default=10, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=999999)
    include_gpu_heavy: bool = True
    include_memory_stress: bool = False
    simulate_only: bool = False


class SchedulerConfigUpdate(BaseModel):
    """Updatable scheduler weights and aging parameters."""

    w_ml_priority: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    w_deadline_urgency: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    w_latency_sensitivity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    w_service_class: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    aging_rate_per_sec: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    max_aging_boost: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    max_wait_threshold_sec: Optional[float] = Field(default=None, ge=0.5, le=300.0)
    starvation_boost: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    fairness_penalty_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rr_quantum_ms: Optional[float] = Field(default=None, ge=5.0, le=1000.0)


class ExperimentRunRequest(BaseModel):
    """Request to execute a comparative scheduling experiment."""

    workload_size: int = Field(default=40, ge=5, le=500)
    seed: int = Field(default=42, ge=0, le=999999)
    mode: str = Field(default="simulated", pattern="^(simulated|real_subset)$")
    simulate_gpu_available: Optional[bool] = None
    simulated_gpu_vram_mb: float = Field(default=8192.0, ge=256.0, le=131072.0)
    algorithms: List[AlgorithmName] = Field(
        default_factory=lambda: [
            AlgorithmName.FCFS,
            AlgorithmName.ROUND_ROBIN,
            AlgorithmName.STATIC_PRIORITY,
            AlgorithmName.SJF,
            AlgorithmName.IADPS,
        ]
    )
    notes: Optional[str] = None


class TaskRecord(BaseModel):
    """Full task representation returned by REST APIs and WebSockets."""

    task_id: str
    name: str
    workload_type: WorkloadType
    service_class: ServiceClass
    input_size: int
    batch_size: int
    iterations: int
    memory_mb: float
    data_transfer_mb: float
    compute_intensity: float
    deadline_ms: float
    target_latency_ms: float
    cpu_compatible: bool
    gpu_compatible: bool

    # ML predictions
    predicted_cpu_time_ms: Optional[float] = None
    predicted_gpu_time_ms: Optional[float] = None
    predicted_latency_ms: Optional[float] = None
    predicted_priority_class: Optional[PriorityLabel] = None
    priority_confidence: Optional[float] = None
    priority_probabilities: Optional[Dict[str, float]] = None
    predicted_latency_sensitive: Optional[int] = None
    latency_sensitivity_confidence: Optional[float] = None

    # Dynamic scheduling state
    status: TaskStatus = TaskStatus.QUEUED
    dynamic_priority_score: float = 0.0
    base_priority_score: float = 0.0
    aging_boost: float = 0.0
    starvation_protected: bool = False
    priority_history: List[Dict[str, Any]] = Field(default_factory=list)

    selected_device: Optional[DeviceType] = None
    execution_mode: Optional[ExecutionMode] = None
    estimated_transfer_time_ms: Optional[float] = None
    estimated_cpu_completion_ms: Optional[float] = None
    estimated_gpu_completion_ms: Optional[float] = None
    scheduling_decision_reason: Optional[str] = None
    scheduling_overhead_ms: Optional[float] = None

    # Timestamps & actual measured performance
    arrival_time: float
    arrival_iso: str
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    waiting_time_ms: float = 0.0
    actual_h2d_time_ms: Optional[float] = None
    actual_compute_time_ms: Optional[float] = None
    actual_d2h_time_ms: Optional[float] = None
    actual_execution_time_ms: Optional[float] = None
    turnaround_time_ms: Optional[float] = None
    deadline_met: Optional[bool] = None
    error_message: Optional[str] = None
    result_summary: Optional[Dict[str, Any]] = None
    math_breakdown: Optional[Dict[str, Any]] = None
