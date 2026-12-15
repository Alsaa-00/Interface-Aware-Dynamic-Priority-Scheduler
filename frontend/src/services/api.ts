import axios from "axios";
import type {
  ExperimentRecord,
  GPUStatusResponse,
  MLStatusResponse,
  SchedulerConfig,
  SchedulerStatus,
  ServiceClass,
  TaskRecord,
  TelemetryPoint,
  WorkloadType,
} from "../types/iadps";

const API_BASE = import.meta.env.VITE_API_BASE || "";

export const apiClient = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

export const iadpsApi = {
  getHealth: async () => {
    const res = await apiClient.get("/api/health");
    return res.data;
  },
  getGpuStatus: async (): Promise<GPUStatusResponse> => {
    const res = await apiClient.get("/api/system/gpu");
    return res.data;
  },
  getSchedulerStatus: async (): Promise<SchedulerStatus> => {
    const res = await apiClient.get("/api/scheduler/status");
    return res.data;
  },
  runSchedulerCycle: async () => {
    const res = await apiClient.post("/api/scheduler/run");
    return res.data;
  },
  updateSchedulerConfig: async (payload: Partial<SchedulerConfig>) => {
    const res = await apiClient.put("/api/scheduler/config", payload);
    return res.data;
  },
  getTelemetryHistory: async (limit = 60): Promise<TelemetryPoint[]> => {
    const res = await apiClient.get(`/api/telemetry/history?limit=${limit}`);
    return res.data.points || [];
  },
  listTasks: async (limit = 200): Promise<TaskRecord[]> => {
    const res = await apiClient.get(`/api/tasks?limit=${limit}`);
    return res.data.tasks || [];
  },
  submitTask: async (payload: {
    name?: string;
    workload_type: WorkloadType;
    input_size: number;
    batch_size: number;
    memory_mb?: number;
    deadline_ms: number;
    target_latency_ms?: number;
    service_class: ServiceClass;
    gpu_compatible?: boolean;
    data_transfer_mb?: number;
    iterations: number;
  }): Promise<TaskRecord> => {
    const res = await apiClient.post("/api/tasks", payload);
    return res.data.task;
  },
  generateBatch: async (payload: {
    count: number;
    seed: number;
    include_gpu_heavy?: boolean;
    include_memory_stress?: boolean;
  }): Promise<TaskRecord[]> => {
    const res = await apiClient.post("/api/tasks/generate", payload);
    return res.data.tasks || [];
  },
  getTaskCalculation: async (taskId: string) => {
    const res = await apiClient.get(`/api/tasks/${taskId}/calculation`);
    return res.data;
  },
  cancelTask: async (taskId: string): Promise<TaskRecord> => {
    const res = await apiClient.post(`/api/tasks/${taskId}/cancel`);
    return res.data.task;
  },
  getMlStatus: async (): Promise<MLStatusResponse> => {
    const res = await apiClient.get("/api/ml/status");
    return res.data;
  },
  retrainMl: async (seed = 42): Promise<MLStatusResponse> => {
    const res = await apiClient.post(`/api/ml/retrain?seed=${seed}`);
    return res.data;
  },
  listExperiments: async (): Promise<ExperimentRecord[]> => {
    const res = await apiClient.get("/api/experiments");
    return res.data.experiments || [];
  },
  runExperiment: async (payload: {
    workload_size: number;
    seed: number;
    mode: "simulated" | "real_subset";
    simulate_gpu_available?: boolean | null;
    simulated_gpu_vram_mb?: number;
  }): Promise<ExperimentRecord> => {
    const res = await apiClient.post("/api/experiments/run", payload);
    return res.data.experiment;
  },
  getLatestComparison: async (experimentId?: string): Promise<ExperimentRecord | null> => {
    const url = experimentId
      ? `/api/experiments/compare?experiment_id=${experimentId}`
      : "/api/experiments/compare";
    const res = await apiClient.get(url);
    return res.data.experiment || null;
  },
  getExportCsvUrl: (experimentId?: string): string => {
    const base = API_BASE || "";
    return experimentId
      ? `${base}/api/experiments/export?experiment_id=${experimentId}`
      : `${base}/api/experiments/export`;
  },
};
