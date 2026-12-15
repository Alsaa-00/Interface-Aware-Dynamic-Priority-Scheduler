export type WorkloadType =
  | "ai_inference"
  | "ai_training"
  | "background_analytics"
  | "matrix_compute"
  | "cpu_bound_control";

export type ServiceClass = "realtime" | "interactive" | "batch" | "background";

export type TaskStatus = "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED" | "CANCELLED";

export type DeviceType = "CPU" | "GPU";

export type ExecutionMode = "REAL_CUDA" | "REAL_CPU" | "SIMULATED";

export type PriorityLabel = "High" | "Medium" | "Low";

export interface PrioritySnapshot {
  timestamp: number;
  wait_ms: number;
  base_score: number;
  aging_boost: number;
  score: number;
  starvation_protected: boolean;
}

export interface MathBreakdown {
  queue_rank?: number;
  queue_size?: number;
  ml?: {
    model_version: string;
    is_trained_rf: boolean;
    gpu_regressor_loaded: boolean;
    priority_n_estimators: number | null;
    priority_votes: Record<string, number> | null;
    priority_probabilities: Record<string, number>;
    latency_n_estimators: number | null;
    latency_votes: Record<string, number> | null;
  };
  priority_and_deadline?: {
    evaluated_at_epoch: number;
    evaluated_at_iso: string;
    arrival_time_epoch: number;
    wait_sec: number;
    wait_ms: number;
    deadline_ms: number;
    expected_exec_ms: number;
    remaining_deadline_ms: number;
    raw_slack_ms: number;
    slack_ms: number;
    deadline_ratio: number;
    deadline_urgency: number;
    ml_priority_label: string;
    ml_priority_base: number;
    ml_confidence: number;
    ml_component: number;
    latency_sensitive: number;
    latency_confidence: number;
    latency_component: number;
    service_class: string;
    service_base: number;
    category_weight: number;
    service_component: number;
    config_weights: {
      w_ml_priority: number;
      w_deadline_urgency: number;
      w_latency_sensitivity: number;
      w_service_class: number;
      w_sum: number;
    };
    effective_weights: {
      w1_ml: number;
      w2_urgency: number;
      w3_latency: number;
      ws_service: number;
      w4_aging: number;
    };
    weighted_contributions: {
      c_ml: number;
      c_urgency: number;
      c_latency: number;
      c_service: number;
      c_aging: number;
    };
    base_priority_score: number;
    aging_rate_per_sec: number;
    max_aging_boost: number;
    max_wait_threshold_sec: number;
    starvation_boost: number;
    deadline_critical_guard_ms: number;
    raw_aging: number;
    aging_boost: number;
    starvation_protected: boolean;
    is_deadline_critical: boolean;
    guard_applied: boolean;
    unclamped_total: number;
    dynamic_priority_score: number;
    priority_tier: string;
  };
  resource_allocation?: {
    selected_device: DeviceType;
    reason: string;
    gpu_feasible: boolean;
    cpu: {
      cpu_compatible: boolean;
      cpu_utilization_pct: number;
      cpu_active_tasks: number;
      cpu_slot_available: boolean;
      cpu_contention_factor: number;
      cpu_queue_delay_ms: number;
      predicted_cpu_time_ms: number;
      estimated_cpu_completion_ms: number;
    };
    gpu: {
      gpu_compatible: boolean;
      cuda_available: boolean;
      gpu_name: string | null;
      gpu_utilization_pct: number | null;
      gpu_active_tasks: number;
      gpu_slot_available: boolean;
      free_vram_mb: number | null;
      task_memory_mb: number;
      gpu_memory_safety_margin_mb: number;
      required_vram_mb: number;
      vram_sufficient: boolean;
      data_transfer_mb: number;
      assumed_pcie_bandwidth_mb_s: number;
      gpu_launch_overhead_ms: number;
      estimated_transfer_time_ms: number;
      gpu_contention_factor: number | null;
      gpu_queue_delay_ms: number | null;
      predicted_gpu_time_ms: number | null;
      fairness_penalty_ms: number | null;
      estimated_gpu_completion_ms: number | null;
      effective_gpu_cost_ms: number | null;
    };
  };
}

export interface TaskRecord {
  task_id: string;
  name: string;
  workload_type: WorkloadType;
  service_class: ServiceClass;
  input_size: number;
  batch_size: number;
  iterations: number;
  memory_mb: number;
  data_transfer_mb: number;
  compute_intensity: number;
  deadline_ms: number;
  target_latency_ms: number;
  cpu_compatible: boolean;
  gpu_compatible: boolean;

  predicted_cpu_time_ms: number | null;
  predicted_gpu_time_ms: number | null;
  predicted_latency_ms: number | null;
  predicted_priority_class: PriorityLabel | null;
  priority_confidence: number | null;
  priority_probabilities: Record<string, number> | null;
  predicted_latency_sensitive: number | null;
  latency_sensitivity_confidence: number | null;

  status: TaskStatus;
  dynamic_priority_score: number;
  base_priority_score: number;
  aging_boost: number;
  starvation_protected: boolean;
  priority_history: PrioritySnapshot[];

  selected_device: DeviceType | null;
  execution_mode: ExecutionMode | null;
  estimated_transfer_time_ms: number | null;
  estimated_cpu_completion_ms: number | null;
  estimated_gpu_completion_ms: number | null;
  scheduling_decision_reason: string | null;
  scheduling_overhead_ms: number | null;

  arrival_time: number;
  arrival_iso: string;
  start_time: number | null;
  completion_time: number | null;
  waiting_time_ms: number;
  actual_h2d_time_ms: number | null;
  actual_compute_time_ms: number | null;
  actual_d2h_time_ms: number | null;
  actual_execution_time_ms: number | null;
  turnaround_time_ms: number | null;
  deadline_met: boolean | null;
  error_message: string | null;
  result_summary: Record<string, unknown> | null;
  math_breakdown?: MathBreakdown | null;
}

export interface GPUPrimaryInfo {
  name: string | null;
  compute_capability: string | null;
  multi_processor_count: number | null;
  total_memory_mb: number | null;
  used_memory_mb: number | null;
  free_memory_mb: number | null;
  memory_utilization_pct: number | null;
  gpu_utilization_pct: number | null;
  temperature_c: number | null;
  power_watts: number | null;
  power_limit_watts: number | null;
  pcie_link_gen: number | null;
  pcie_link_width: number | null;
  pcie_tx_kb_s: number | null;
  pcie_rx_kb_s: number | null;
}

export interface GPUStatusResponse {
  gpu_detected: boolean;
  cuda_available: boolean;
  nvml_available: boolean;
  nvml_error: string | null;
  driver_version: string | null;
  nvml_cuda_version: string | null;
  torch_version: string | null;
  torch_cuda_version: string | null;
  torch_error: string | null;
  primary_gpu: GPUPrimaryInfo | null;
  devices: Record<string, unknown>[];
  warning: string | null;
  active_gpu_task_ids?: string[];
}

export interface TelemetryPoint {
  timestamp: number;
  time_label: string;
  cpu_utilization_pct: number;
  ram_utilization_pct: number;
  gpu_utilization_pct: number | null;
  gpu_memory_used_mb: number | null;
  gpu_memory_total_mb: number | null;
  gpu_temperature_c: number | null;
  queued: number;
  running: number;
  completed: number;
  failed: number;
  avg_latency_ms: number;
  throughput_tps: number;
}

export interface SchedulerConfig {
  w_ml_priority: number;
  w_deadline_urgency: number;
  w_latency_sensitivity: number;
  w_service_class: number;
  aging_rate_per_sec: number;
  max_aging_boost: number;
  max_wait_threshold_sec: number;
  starvation_boost: number;
  deadline_critical_guard_ms: number;
  assumed_pcie_bandwidth_mb_s: number;
  gpu_launch_overhead_ms: number;
  gpu_memory_safety_margin_mb: number;
  max_concurrent_cpu_tasks: number;
  max_concurrent_gpu_tasks: number;
  fairness_penalty_weight: number;
  rr_quantum_ms: number;
}

export interface SchedulerStatus {
  running: boolean;
  scheduling_cycles: number;
  last_tick_time: number | null;
  counts: Record<TaskStatus, number>;
  total_tasks: number;
  avg_latency_ms: number;
  throughput_tps: number;
  cpu_active_ids: string[];
  gpu_active_ids: string[];
  config: SchedulerConfig;
  resources: {
    cpu: {
      platform: string;
      architecture: string;
      physical_cores: number;
      logical_cores: number;
      cpu_utilization_pct: number;
      per_core_utilization_pct: number[];
      cpu_freq_mhz: number | null;
      ram_total_mb: number;
      ram_used_mb: number;
      ram_available_mb: number;
      ram_utilization_pct: number;
    };
    gpu: GPUStatusResponse;
    scheduler_load: {
      cpu_active_tasks: number;
      gpu_active_tasks: number;
      queued_tasks: number;
      active_gpu_task_ids: string[];
    };
    summary: {
      cpu_utilization_pct: number;
      ram_utilization_pct: number;
      cuda_available: boolean;
      gpu_detected: boolean;
      gpu_name: string | null;
      gpu_utilization_pct: number | null;
      gpu_memory_used_mb: number | null;
      gpu_memory_free_mb: number | null;
      gpu_memory_total_mb: number | null;
      gpu_temperature_c: number | null;
    };
  };
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
}

export interface MLStatusResponse {
  is_trained: boolean;
  gpu_regressor_loaded: boolean;
  model_version?: string;
  trained_at?: string;
  training_status?: string;
  total_samples?: number;
  gpu_measured_samples?: number;
  leakage_prevention?: string;
  models?: {
    cpu_time_regressor?: {
      algorithm: string;
      status: string;
      metrics: {
        train_samples: number;
        val_samples: number;
        test_samples: number;
        mae_ms: number;
        rmse_ms: number;
        r2_score: number;
        feature_importances: FeatureImportanceItem[];
      };
    };
    gpu_time_regressor?: {
      algorithm: string;
      status: string;
      metrics: {
        train_samples: number;
        val_samples: number;
        test_samples: number;
        mae_ms: number;
        rmse_ms: number;
        r2_score: number;
        feature_importances: FeatureImportanceItem[];
      } | null;
    };
    priority_agent?: {
      algorithm: string;
      status: string;
      metrics: {
        classes: string[];
        accuracy: number;
        precision_weighted: number;
        recall_weighted: number;
        f1_weighted: number;
        feature_importances: FeatureImportanceItem[];
      };
    };
    latency_sensitivity_agent?: {
      algorithm: string;
      status: string;
      metrics: {
        accuracy: number;
        precision: number;
        recall: number;
        f1_score: number;
        roc_auc: number | null;
        feature_importances: FeatureImportanceItem[];
      };
    };
  };
}

export interface AlgorithmResult {
  algorithm: string;
  mode: string;
  tasks_completed: number;
  cpu_tasks: number;
  gpu_tasks: number;
  avg_execution_time_ms: number;
  avg_waiting_time_ms: number;
  avg_turnaround_time_ms: number;
  avg_response_time_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  deadline_misses: number;
  deadline_miss_ratio_pct: number;
  throughput_tps: number;
  makespan_ms: number;
  cpu_utilization_pct: number;
  gpu_utilization_pct: number;
  avg_gpu_memory_used_mb: number;
  avg_transfer_overhead_ms: number;
  transfer_overhead_pct: number;
  avg_scheduling_overhead_ms: number;
  fairness_index: number;
  starvation_rate_pct: number;
}

export interface ExperimentRecord {
  experiment_id: string;
  created_at: string;
  mode: "SIMULATED" | "REAL_HARDWARE";
  seed: number;
  workload_size: number;
  hardware_config: {
    cpu_cores: number;
    real_cuda_available: boolean;
    experiment_gpu_enabled: boolean;
    gpu_name: string;
    gpu_vram_mb: number;
  };
  model_version: string;
  results: AlgorithmResult[];
  notes: string;
}
