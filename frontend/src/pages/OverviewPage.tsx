import React from "react";
import {
  Activity,
  Calculator,
  CheckCircle2,
  Clock,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  Loader2,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  DeviceBadge,
  PriorityBadge,
  StatCard,
  TaskStatusBadge,
} from "../components/StatusBadges";
import type {
  GPUStatusResponse,
  SchedulerStatus,
  TaskRecord,
  TelemetryPoint,
} from "../types/iadps";

export function OverviewPage({
  schedulerStatus,
  gpuStatus,
  tasks,
  telemetry,
  onViewCalculation,
}: {
  schedulerStatus: SchedulerStatus | null;
  gpuStatus: GPUStatusResponse | null;
  tasks: TaskRecord[];
  telemetry: TelemetryPoint[];
  onViewCalculation?: (taskId: string) => void;
}) {
  const counts = schedulerStatus?.counts ?? {
    QUEUED: 0,
    RUNNING: 0,
    COMPLETED: 0,
    FAILED: 0,
    CANCELLED: 0,
  };
  const summary = schedulerStatus?.resources.summary;
  const primaryGpu = gpuStatus?.primary_gpu;

  const gpuMemDisplay =
    primaryGpu?.used_memory_mb != null && primaryGpu?.total_memory_mb != null
      ? `${Math.round(primaryGpu.used_memory_mb)} / ${Math.round(primaryGpu.total_memory_mb)} MB`
      : "N/A";

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="Total Submitted Tasks"
          value={schedulerStatus?.total_tasks ?? 0}
          subtitle={`${counts.COMPLETED} completed • ${counts.FAILED} failed`}
          icon={Layers}
          accent="blue"
        />
        <StatCard
          title="Running / Queued"
          value={`${counts.RUNNING} / ${counts.QUEUED}`}
          subtitle={`Scheduler cycles: ${schedulerStatus?.scheduling_cycles ?? 0}`}
          icon={counts.RUNNING > 0 ? Loader2 : Clock}
          accent="cyan"
        />
        <StatCard
          title="CPU Utilization"
          value={`${summary?.cpu_utilization_pct ?? 0}%`}
          subtitle={`${schedulerStatus?.resources.cpu.logical_cores ?? 0} logical cores • RAM ${summary?.ram_utilization_pct ?? 0}%`}
          icon={Cpu}
          accent="blue"
        />
        <StatCard
          title="NVIDIA GPU Utilization"
          value={
            gpuStatus?.gpu_detected && primaryGpu?.gpu_utilization_pct != null
              ? `${primaryGpu.gpu_utilization_pct}%`
              : "Unavailable"
          }
          subtitle={
            gpuStatus?.cuda_available
              ? `${primaryGpu?.name ?? "NVIDIA GPU"} (CUDA Ready)`
              : gpuStatus?.warning || "No CUDA GPU detected"
          }
          icon={Zap}
          accent={gpuStatus?.cuda_available ? "emerald" : "amber"}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="GPU Memory Usage"
          value={gpuMemDisplay}
          subtitle={
            primaryGpu?.memory_utilization_pct != null
              ? `${primaryGpu.memory_utilization_pct}% VRAM occupied`
              : "NVML memory telemetry unavailable"
          }
          icon={HardDrive}
          accent="cyan"
        />
        <StatCard
          title="Avg Task Turnaround"
          value={`${schedulerStatus?.avg_latency_ms ?? 0} ms`}
          subtitle="Measured end-to-end completion latency"
          icon={Gauge}
          accent="blue"
        />
        <StatCard
          title="System Throughput"
          value={`${schedulerStatus?.throughput_tps ?? 0} tasks/s`}
          subtitle="Completed tasks / uptime"
          icon={Activity}
          accent="emerald"
        />
        <StatCard
          title="Completed Tasks"
          value={counts.COMPLETED}
          subtitle={`${tasks.filter((t) => t.selected_device === "GPU").length} GPU • ${tasks.filter((t) => t.selected_device === "CPU").length} CPU`}
          icon={CheckCircle2}
          accent="emerald"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Live CPU & NVIDIA GPU Utilization (%)
              </h3>
              <p className="text-xs text-slate-400">
                Real-time telemetry sampled from psutil & NVML
              </p>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={telemetry}>
                <defs>
                  <linearGradient id="cpuGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="gpuGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#06b6d4" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time_label" stroke="#64748b" fontSize={11} />
                <YAxis domain={[0, 100]} stroke="#64748b" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#1e293b",
                    color: "#e2e8f0",
                  }}
                />
                <Legend />
                <Area
                  type="monotone"
                  dataKey="cpu_utilization_pct"
                  name="CPU %"
                  stroke="#3b82f6"
                  fill="url(#cpuGrad)"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="gpu_utilization_pct"
                  name="GPU %"
                  stroke="#06b6d4"
                  fill="url(#gpuGrad)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-100">
              Queue Depth & Average Latency Trend
            </h3>
            <p className="text-xs text-slate-400">
              Live queued/running task counts and average turnaround latency (ms)
            </p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetry}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time_label" stroke="#64748b" fontSize={11} />
                <YAxis yAxisId="left" stroke="#64748b" fontSize={11} />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  stroke="#64748b"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#1e293b",
                    color: "#e2e8f0",
                  }}
                />
                <Legend />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="queued"
                  name="Queued"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="running"
                  name="Running"
                  stroke="#06b6d4"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="avg_latency_ms"
                  name="Avg Latency (ms)"
                  stroke="#10b981"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <h3 className="mb-3 text-sm font-semibold text-slate-100">
          Recent Scheduled Tasks
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Task ID</th>
                <th className="py-2 pr-4">Workload</th>
                <th className="py-2 pr-4">Predicted Priority</th>
                <th className="py-2 pr-4">Dynamic Score</th>
                <th className="py-2 pr-4">Device</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Exec Time</th>
                <th className="py-2 pr-4">Calculation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {tasks.slice(0, 8).map((t) => (
                <tr key={t.task_id} className="hover:bg-slate-900/50">
                  <td className="py-2.5 pr-4 font-mono text-cyan-300">
                    {t.task_id}
                  </td>
                  <td className="py-2.5 pr-4 text-slate-200">{t.name}</td>
                  <td className="py-2.5 pr-4">
                    <PriorityBadge
                      label={t.predicted_priority_class}
                      confidence={t.priority_confidence}
                    />
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-200">
                    {t.dynamic_priority_score.toFixed(1)}
                  </td>
                  <td className="py-2.5 pr-4">
                    <DeviceBadge
                      device={t.selected_device}
                      mode={t.execution_mode}
                    />
                  </td>
                  <td className="py-2.5 pr-4">
                    <TaskStatusBadge status={t.status} />
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {t.actual_execution_time_ms != null
                      ? `${t.actual_execution_time_ms.toFixed(2)} ms`
                      : "—"}
                  </td>
                  <td className="py-2.5 pr-4">
                    {onViewCalculation && (
                      <button
                        onClick={() => onViewCalculation(t.task_id)}
                        className="inline-flex items-center gap-1 rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                      >
                        <Calculator className="h-3 w-3" /> View Calculation
                      </button>
                    )}
                  </td>
                </tr>
              ))}
              {tasks.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-slate-500">
                    No tasks submitted yet. Submit a task or generate a mixed workload on the Workload Management page.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
