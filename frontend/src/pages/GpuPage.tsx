import React from "react";
import {
  AlertTriangle,
  Cpu,
  Flame,
  HardDrive,
  ShieldCheck,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StatCard, TaskStatusBadge } from "../components/StatusBadges";
import type {
  GPUStatusResponse,
  TaskRecord,
  TelemetryPoint,
} from "../types/iadps";

export function GpuPage({
  gpuStatus,
  tasks,
  telemetry,
}: {
  gpuStatus: GPUStatusResponse | null;
  tasks: TaskRecord[];
  telemetry: TelemetryPoint[];
}) {
  const gpu = gpuStatus?.primary_gpu;
  const gpuTasks = tasks.filter((t) => t.selected_device === "GPU");
  const activeGpuTasks = gpuTasks.filter((t) => t.status === "RUNNING");

  const usedPct = gpu?.memory_utilization_pct ?? 0;

  return (
    <div className="space-y-6">
      {(!gpuStatus?.gpu_detected || !gpuStatus?.cuda_available) && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 p-4 text-sm text-amber-200">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <p className="font-semibold">
              {gpuStatus?.gpu_detected
                ? "CUDA Execution Unavailable"
                : "No NVIDIA GPU Detected"}
            </p>
            <p className="mt-1 text-xs text-amber-300/90">
              {gpuStatus?.warning ||
                "NVML/CUDA hardware unavailable. No fabricated GPU telemetry is shown."}
            </p>
          </div>
        </div>
      )}

      {gpuStatus?.gpu_detected && gpuStatus.cuda_available && (
        <div className="flex items-center gap-3 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4 text-xs text-emerald-200">
          <ShieldCheck className="h-5 w-5 text-emerald-400" />
          <div>
            <span className="font-semibold">
              Real NVIDIA CUDA Hardware Active:
            </span>{" "}
            {gpu?.name} • Driver {gpuStatus.driver_version ?? "N/A"} • PyTorch{" "}
            {gpuStatus.torch_version} (CUDA {gpuStatus.torch_cuda_version}) •{" "}
            Compute Capability {gpu?.compute_capability ?? "N/A"}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="GPU Model"
          value={gpu?.name ?? "None Detected"}
          subtitle={
            gpuStatus?.cuda_available
              ? `SMs: ${gpu?.multi_processor_count ?? "N/A"} • CC ${gpu?.compute_capability ?? "N/A"}`
              : "CUDA Unavailable"
          }
          icon={Zap}
          accent={gpuStatus?.cuda_available ? "emerald" : "rose"}
        />
        <StatCard
          title="GPU Core Utilization"
          value={
            gpu?.gpu_utilization_pct != null
              ? `${gpu.gpu_utilization_pct}%`
              : "N/A"
          }
          subtitle={`Driver: ${gpuStatus?.driver_version ?? "Unavailable"}`}
          icon={Cpu}
          accent="cyan"
        />
        <StatCard
          title="VRAM Usage"
          value={
            gpu?.used_memory_mb != null && gpu?.total_memory_mb != null
              ? `${Math.round(gpu.used_memory_mb)} / ${Math.round(gpu.total_memory_mb)} MB`
              : "N/A"
          }
          subtitle={
            gpu?.free_memory_mb != null
              ? `${Math.round(gpu.free_memory_mb)} MB free`
              : "Memory telemetry unavailable"
          }
          icon={HardDrive}
          accent="blue"
        />
        <StatCard
          title="Temperature & Power"
          value={
            gpu?.temperature_c != null ? `${gpu.temperature_c} °C` : "N/A"
          }
          subtitle={
            gpu?.power_watts != null
              ? `${gpu.power_watts} W / ${gpu.power_limit_watts ?? "?"} W`
              : "Power telemetry unavailable"
          }
          icon={Flame}
          accent="amber"
        />
      </div>

      {gpu && gpu.total_memory_mb != null && (
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">
              VRAM Allocation Bar
            </span>
            <span className="font-mono text-cyan-300">
              {usedPct.toFixed(1)}% ({Math.round(gpu.used_memory_mb ?? 0)} MB /{" "}
              {Math.round(gpu.total_memory_mb)} MB)
            </span>
          </div>
          <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-400 transition-all"
              style={{ width: `${Math.min(100, Math.max(2, usedPct))}%` }}
            />
          </div>
          <div className="mt-3 flex flex-wrap gap-6 text-xs text-slate-400">
            <span>
              PCIe Link:{" "}
              <strong className="text-slate-200">
                {gpu.pcie_link_gen != null
                  ? `Gen ${gpu.pcie_link_gen} x${gpu.pcie_link_width}`
                  : "Not exposed by driver"}
              </strong>
            </span>
            <span>
              PCIe TX/RX:{" "}
              <strong className="text-slate-200">
                {gpu.pcie_tx_kb_s != null
                  ? `${gpu.pcie_tx_kb_s} / ${gpu.pcie_rx_kb_s} KB/s`
                  : "Not supported on WDDM/WSL2 NVML"}
              </strong>
            </span>
            <span>
              Active GPU Tasks:{" "}
              <strong className="text-cyan-300">{activeGpuTasks.length}</strong>
            </span>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">
            GPU Utilization History (%)
          </h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={telemetry}>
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
                <Area
                  type="monotone"
                  dataKey="gpu_utilization_pct"
                  name="GPU Util %"
                  stroke="#10b981"
                  fill="#10b98133"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">
            GPU Task Execution Log ({gpuTasks.length})
          </h3>
          <div className="max-h-60 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Task ID</th>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">H2D (ms)</th>
                  <th className="py-2 pr-3">CUDA Kernel</th>
                  <th className="py-2 pr-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {gpuTasks.slice(0, 12).map((t) => (
                  <tr key={t.task_id}>
                    <td className="py-2 pr-3 font-mono text-cyan-300">
                      {t.task_id}
                    </td>
                    <td className="py-2 pr-3 font-mono text-emerald-300">
                      {t.execution_mode ?? "PENDING"}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {t.actual_h2d_time_ms != null
                        ? t.actual_h2d_time_ms.toFixed(2)
                        : "—"}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-200">
                      {t.actual_compute_time_ms != null
                        ? `${t.actual_compute_time_ms.toFixed(2)} ms`
                        : "—"}
                    </td>
                    <td className="py-2 pr-3">
                      <TaskStatusBadge status={t.status} />
                    </td>
                  </tr>
                ))}
                {gpuTasks.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-6 text-center text-slate-500">
                      No tasks executed on GPU yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
