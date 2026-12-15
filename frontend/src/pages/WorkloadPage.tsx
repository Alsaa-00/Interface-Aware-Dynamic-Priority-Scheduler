import React, { useState } from "react";
import { Calculator, Play, Sparkles, XCircle } from "lucide-react";
import {
  DeviceBadge,
  LatencyBadge,
  PriorityBadge,
  TaskStatusBadge,
} from "../components/StatusBadges";
import { iadpsApi } from "../services/api";
import type { ServiceClass, TaskRecord, WorkloadType } from "../types/iadps";

export function WorkloadPage({
  tasks,
  onRefresh,
  onViewCalculation,
}: {
  tasks: TaskRecord[];
  onRefresh: () => void;
  onViewCalculation?: (taskId: string) => void;
}) {
  const [name, setName] = useState("");
  const [workloadType, setWorkloadType] = useState<WorkloadType>("ai_inference");
  const [serviceClass, setServiceClass] = useState<ServiceClass>("interactive");
  const [inputSize, setInputSize] = useState(1024);
  const [batchSize, setBatchSize] = useState(32);
  const [iterations, setIterations] = useState(2);
  const [deadlineMs, setDeadlineMs] = useState(350);
  const [memoryMb, setMemoryMb] = useState<string>("");
  const [transferMb, setTransferMb] = useState<string>("");
  const [gpuCompatible, setGpuCompatible] = useState(true);

  const [batchCount, setBatchCount] = useState(10);
  const [batchSeed, setBatchSeed] = useState(42);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  const handleSubmitTask = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setFeedback(null);
    try {
      const created = await iadpsApi.submitTask({
        name: name.trim() || undefined,
        workload_type: workloadType,
        service_class: serviceClass,
        input_size: Number(inputSize),
        batch_size: Number(batchSize),
        iterations: Number(iterations),
        deadline_ms: Number(deadlineMs),
        memory_mb: memoryMb.trim() ? Number(memoryMb) : undefined,
        data_transfer_mb: transferMb.trim() ? Number(transferMb) : undefined,
        gpu_compatible: gpuCompatible,
      });
      setFeedback(
        `Submitted ${created.task_id} — ML predicted Priority=${created.predicted_priority_class}, LatencySensitive=${created.predicted_latency_sensitive ? "Yes" : "No"}, queued for automatic CPU/GPU scheduling.`
      );
      setName("");
      onRefresh();
    } catch (err) {
      setFeedback(
        `Submission failed: ${err instanceof Error ? err.message : "Unknown error"}`
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleGenerateBatch = async () => {
    setSubmitting(true);
    setFeedback(null);
    try {
      const list = await iadpsApi.generateBatch({
        count: Number(batchCount),
        seed: Number(batchSeed),
        include_gpu_heavy: true,
        include_memory_stress: true,
      });
      setFeedback(
        `Generated & auto-queued ${list.length} mixed tasks (seed=${batchSeed}).`
      );
      onRefresh();
    } catch (err) {
      setFeedback(
        `Batch generation failed: ${err instanceof Error ? err.message : "Unknown error"}`
      );
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (taskId: string) => {
    await iadpsApi.cancelTask(taskId);
    onRefresh();
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <form
          onSubmit={handleSubmitTask}
          className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5 lg:col-span-2"
        >
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Automatic Task Submission
              </h2>
              <p className="text-xs text-slate-400">
                Task ID, arrival time, priority prediction, latency sensitivity, and CPU/GPU placement are decided automatically.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Task Name (Optional)
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. resnet-batch-infer"
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Workload Type
              </label>
              <select
                value={workloadType}
                onChange={(e) => setWorkloadType(e.target.value as WorkloadType)}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              >
                <option value="ai_inference">AI Inference</option>
                <option value="ai_training">AI Training</option>
                <option value="matrix_compute">Matrix Computation</option>
                <option value="background_analytics">Background Analytics</option>
                <option value="cpu_bound_control">CPU-Bound Control</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Service Class
              </label>
              <select
                value={serviceClass}
                onChange={(e) => setServiceClass(e.target.value as ServiceClass)}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              >
                <option value="realtime">Realtime</option>
                <option value="interactive">Interactive</option>
                <option value="batch">Batch</option>
                <option value="background">Background</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Input Size (Dim)
              </label>
              <input
                type="number"
                min={16}
                max={8192}
                value={inputSize}
                onChange={(e) => setInputSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Batch Size
              </label>
              <input
                type="number"
                min={1}
                max={1024}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Iterations
              </label>
              <input
                type="number"
                min={1}
                max={50}
                value={iterations}
                onChange={(e) => setIterations(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Deadline Target (ms)
              </label>
              <input
                type="number"
                min={10}
                max={600000}
                value={deadlineMs}
                onChange={(e) => setDeadlineMs(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Memory Req MB (Optional Auto)
              </label>
              <input
                type="number"
                min={1}
                max={65536}
                value={memoryMb}
                onChange={(e) => setMemoryMb(e.target.value)}
                placeholder="Auto-estimated"
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs text-slate-400">
                PCIe Transfer MB (Optional Auto)
              </label>
              <input
                type="number"
                min={0}
                step="0.1"
                value={transferMb}
                onChange={(e) => setTransferMb(e.target.value)}
                placeholder="Auto-estimated"
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={gpuCompatible}
                onChange={(e) => setGpuCompatible(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              GPU Kernel Compatible (Scheduler still evaluates VRAM, PCIe & speed)
            </label>

            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-blue-600 to-cyan-500 px-4 py-2 text-sm font-medium text-white shadow hover:from-blue-500 hover:to-cyan-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {submitting ? "Submitting..." : "Submit Task"}
            </button>
          </div>
        </form>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <h2 className="text-base font-semibold text-slate-100">
            Mixed Workload Generator
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Submit a reproducible mixed batch of inference, training, matrix, analytics, and memory-stress tasks.
          </p>

          <div className="mt-4 space-y-3">
            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Number of Tasks
              </label>
              <input
                type="number"
                min={1}
                max={60}
                value={batchCount}
                onChange={(e) => setBatchCount(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-slate-400">
                Random Seed
              </label>
              <input
                type="number"
                min={0}
                value={batchSeed}
                onChange={(e) => setBatchSeed(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <button
              type="button"
              onClick={handleGenerateBatch}
              disabled={submitting}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-4 py-2.5 text-sm font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              Generate & Auto-Schedule Batch
            </button>
          </div>

          {feedback && (
            <div className="mt-4 rounded-lg border border-cyan-500/30 bg-cyan-950/30 p-3 text-xs text-cyan-200">
              {feedback}
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">
            Live Task Queue & Execution Log ({tasks.length})
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Task ID</th>
                <th className="py-2 pr-3">Name / Type</th>
                <th className="py-2 pr-3">Size / Batch</th>
                <th className="py-2 pr-3">Mem / Xfer</th>
                <th className="py-2 pr-3">ML Priority</th>
                <th className="py-2 pr-3">Latency Sens.</th>
                <th className="py-2 pr-3">Dyn Score</th>
                <th className="py-2 pr-3">Device</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Actual Time</th>
                <th className="py-2 pr-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {tasks.map((t) => (
                <tr key={t.task_id} className="hover:bg-slate-900/50">
                  <td className="py-2.5 pr-3 font-mono text-cyan-300">
                    {t.task_id}
                  </td>
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-slate-200">{t.name}</div>
                    <div className="text-[11px] text-slate-400">
                      {t.workload_type} • {t.service_class}
                    </div>
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-slate-300">
                    {t.input_size} × {t.batch_size}
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-slate-300">
                    {t.memory_mb.toFixed(0)}MB / {t.data_transfer_mb.toFixed(1)}MB
                  </td>
                  <td className="py-2.5 pr-3">
                    <PriorityBadge
                      label={t.predicted_priority_class}
                      confidence={t.priority_confidence}
                    />
                  </td>
                  <td className="py-2.5 pr-3">
                    <LatencyBadge
                      sensitive={t.predicted_latency_sensitive}
                      confidence={t.latency_sensitivity_confidence}
                    />
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-slate-200">
                    {t.dynamic_priority_score.toFixed(1)}
                    {t.aging_boost > 0 && (
                      <span className="ml-1 text-[10px] text-amber-300">
                        +{t.aging_boost.toFixed(1)}
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 pr-3">
                    <DeviceBadge
                      device={t.selected_device}
                      mode={t.execution_mode}
                    />
                  </td>
                  <td className="py-2.5 pr-3">
                    <TaskStatusBadge status={t.status} />
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-slate-300">
                    {t.actual_execution_time_ms != null
                      ? `${t.actual_execution_time_ms.toFixed(2)} ms`
                      : "—"}
                  </td>
                  <td className="py-2.5 pr-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {onViewCalculation && (
                        <button
                          onClick={() => onViewCalculation(t.task_id)}
                          className="inline-flex items-center gap-1 rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                        >
                          <Calculator className="h-3 w-3" /> View Calculation
                        </button>
                      )}
                      {t.status === "QUEUED" && (
                        <button
                          onClick={() => handleCancel(t.task_id)}
                          className="inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/20"
                        >
                          <XCircle className="h-3 w-3" /> Cancel
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
