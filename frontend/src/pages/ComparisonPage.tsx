import React, { useState } from "react";
import { BarChart3, Play } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { iadpsApi } from "../services/api";
import type { ExperimentRecord } from "../types/iadps";

export function ComparisonPage({
  latestExperiment,
  onExperimentCompleted,
}: {
  latestExperiment: ExperimentRecord | null;
  onExperimentCompleted: (exp: ExperimentRecord) => void;
}) {
  const [workloadSize, setWorkloadSize] = useState(40);
  const [seed, setSeed] = useState(42);
  const [mode, setMode] = useState<"simulated" | "real_subset">("simulated");
  const [simGpuEnabled, setSimGpuEnabled] = useState(true);
  const [simVramMb, setSimVramMb] = useState(8192);
  const [running, setRunning] = useState(false);

  const handleRun = async () => {
    setRunning(true);
    try {
      const exp = await iadpsApi.runExperiment({
        workload_size: Number(workloadSize),
        seed: Number(seed),
        mode,
        simulate_gpu_available: mode === "simulated" ? simGpuEnabled : null,
        simulated_gpu_vram_mb: Number(simVramMb),
      });
      onExperimentCompleted(exp);
    } finally {
      setRunning(false);
    }
  };

  const results = latestExperiment?.results ?? [];

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              5-Policy Comparative Benchmark
            </h2>
            <p className="text-xs text-slate-400">
              Evaluates FCFS, Round Robin, Static Priority, SJF, and Proposed IADPS on identical reproducible workloads
            </p>
          </div>
          {latestExperiment && (
            <span
              className={`rounded-full border px-3 py-1 text-xs font-semibold ${
                latestExperiment.mode === "SIMULATED"
                  ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              }`}
            >
              {latestExperiment.mode === "SIMULATED"
                ? "SIMULATED BENCHMARK"
                : "REAL HARDWARE BENCHMARK"}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Workload Size
            </label>
            <input
              type="number"
              min={5}
              max={300}
              value={workloadSize}
              onChange={(e) => setWorkloadSize(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Random Seed
            </label>
            <input
              type="number"
              min={0}
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Execution Mode
            </label>
            <select
              value={mode}
              onChange={(e) =>
                setMode(e.target.value as "simulated" | "real_subset")
              }
              className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100"
            >
              <option value="simulated">Simulated Discrete-Event</option>
              <option value="real_subset">Real CPU/CUDA Subset (12 tasks)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              GPU Enabled (Sim)
            </label>
            <select
              disabled={mode !== "simulated"}
              value={simGpuEnabled ? "yes" : "no"}
              onChange={(e) => setSimGpuEnabled(e.target.value === "yes")}
              className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100 disabled:opacity-50"
            >
              <option value="yes">Yes (Heterogeneous CPU+GPU)</option>
              <option value="no">No (CPU-Only Fallback)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-400">
              Sim VRAM (MB)
            </label>
            <input
              type="number"
              disabled={mode !== "simulated"}
              value={simVramMb}
              onChange={(e) => setSimVramMb(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100 disabled:opacity-50"
            />
          </div>
          <div className="flex items-end">
            <button
              onClick={handleRun}
              disabled={running}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-blue-600 to-cyan-500 px-4 py-2 text-xs font-medium text-white hover:from-blue-500 hover:to-cyan-400 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? "Running..." : "Run Comparison"}
            </button>
          </div>
        </div>
      </div>

      {results.length > 0 ? (
        <>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">
                Average Waiting Time & Turnaround Latency (ms)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="algorithm" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#1e293b",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Bar
                      dataKey="avg_waiting_time_ms"
                      name="Avg Wait (ms)"
                      fill="#f59e0b"
                    />
                    <Bar
                      dataKey="avg_turnaround_time_ms"
                      name="Avg Turnaround (ms)"
                      fill="#06b6d4"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">
                Deadline Miss Ratio (%) & Starvation Rate (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="algorithm" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#1e293b",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Bar
                      dataKey="deadline_miss_ratio_pct"
                      name="Deadline Miss %"
                      fill="#f43f5e"
                    />
                    <Bar
                      dataKey="starvation_rate_pct"
                      name="Starvation %"
                      fill="#a855f7"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">
                Throughput (tasks/s) & Makespan (ms)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="algorithm" stroke="#94a3b8" fontSize={11} />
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
                    <Bar
                      yAxisId="left"
                      dataKey="throughput_tps"
                      name="Throughput (tasks/s)"
                      fill="#10b981"
                    />
                    <Bar
                      yAxisId="right"
                      dataKey="makespan_ms"
                      name="Makespan (ms)"
                      fill="#3b82f6"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
              <h3 className="mb-3 text-sm font-semibold text-slate-100">
                CPU vs GPU Utilization (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="algorithm" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#1e293b",
                        color: "#e2e8f0",
                      }}
                    />
                    <Legend />
                    <Bar
                      dataKey="cpu_utilization_pct"
                      name="CPU Util %"
                      fill="#3b82f6"
                    />
                    <Bar
                      dataKey="gpu_utilization_pct"
                      name="GPU Util %"
                      fill="#06b6d4"
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">
              Quantitative Metrics Table ({latestExperiment?.experiment_id})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Algorithm</th>
                    <th className="py-2 pr-3">CPU / GPU Tasks</th>
                    <th className="py-2 pr-3">Avg Wait (ms)</th>
                    <th className="py-2 pr-3">Avg Turnaround</th>
                    <th className="py-2 pr-3">P95 Latency</th>
                    <th className="py-2 pr-3">Deadline Misses</th>
                    <th className="py-2 pr-3">Throughput</th>
                    <th className="py-2 pr-3">Makespan</th>
                    <th className="py-2 pr-3">Fairness</th>
                    <th className="py-2 pr-3">Starvation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {results.map((r) => (
                    <tr
                      key={r.algorithm}
                      className={
                        r.algorithm === "IADPS" ? "bg-cyan-950/20" : ""
                      }
                    >
                      <td className="py-2.5 pr-3 font-sans font-semibold text-cyan-300">
                        {r.algorithm}
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        {r.cpu_tasks} / {r.gpu_tasks}
                      </td>
                      <td className="py-2.5 pr-3 text-slate-200">
                        {r.avg_waiting_time_ms.toFixed(2)}
                      </td>
                      <td className="py-2.5 pr-3 text-slate-200">
                        {r.avg_turnaround_time_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        {r.p95_latency_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2.5 pr-3 text-rose-300">
                        {r.deadline_misses} ({r.deadline_miss_ratio_pct}%)
                      </td>
                      <td className="py-2.5 pr-3 text-emerald-300">
                        {r.throughput_tps.toFixed(2)} /s
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        {r.makespan_ms.toFixed(1)} ms
                      </td>
                      <td className="py-2.5 pr-3 text-cyan-300">
                        {r.fairness_index.toFixed(3)}
                      </td>
                      <td className="py-2.5 pr-3 text-purple-300">
                        {r.starvation_rate_pct}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#0b1222] py-14 text-slate-400">
          <BarChart3 className="mb-2 h-8 w-8 text-cyan-500/60" />
          <p className="text-sm">
            Click &ldquo;Run Comparison&rdquo; above to benchmark FCFS, Round Robin, Static Priority, SJF, and IADPS.
          </p>
        </div>
      )}
    </div>
  );
}
