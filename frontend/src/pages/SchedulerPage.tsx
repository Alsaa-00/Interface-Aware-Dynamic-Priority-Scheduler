import React, { useEffect, useState } from "react";
import { Calculator, RefreshCw, Save, ShieldCheck, Sliders } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DeviceBadge, TaskStatusBadge } from "../components/StatusBadges";
import { iadpsApi } from "../services/api";
import type { SchedulerConfig, SchedulerStatus, TaskRecord } from "../types/iadps";

export function SchedulerPage({
  tasks,
  schedulerStatus,
  onRefresh,
  onViewCalculation,
}: {
  tasks: TaskRecord[];
  schedulerStatus: SchedulerStatus | null;
  onRefresh: () => void;
  onViewCalculation?: (taskId: string) => void;
}) {
  const [selectedTaskId, setSelectedTaskId] = useState<string>("");
  const [cfg, setCfg] = useState<Partial<SchedulerConfig>>({});
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    if (schedulerStatus?.config) {
      setCfg(schedulerStatus.config);
    }
  }, [schedulerStatus?.config]);

  useEffect(() => {
    if (!selectedTaskId && tasks.length > 0) {
      setSelectedTaskId(tasks[0].task_id);
    }
  }, [tasks, selectedTaskId]);

  const activeTask =
    tasks.find((t) => t.task_id === selectedTaskId) || tasks[0] || null;

  const handleSaveConfig = async () => {
    setSaving(true);
    setMsg(null);
    try {
      await iadpsApi.updateSchedulerConfig({
        w_ml_priority: Number(cfg.w_ml_priority),
        w_deadline_urgency: Number(cfg.w_deadline_urgency),
        w_latency_sensitivity: Number(cfg.w_latency_sensitivity),
        w_service_class: Number(cfg.w_service_class),
        aging_rate_per_sec: Number(cfg.aging_rate_per_sec),
        max_aging_boost: Number(cfg.max_aging_boost),
        max_wait_threshold_sec: Number(cfg.max_wait_threshold_sec),
        starvation_boost: Number(cfg.starvation_boost),
      });
      setMsg("Updated dynamic priority weights and aging rates.");
      onRefresh();
    } catch (err) {
      setMsg(`Failed: ${err instanceof Error ? err.message : "error"}`);
    } finally {
      setSaving(false);
    }
  };

  const handleRunCycle = async () => {
    await iadpsApi.runSchedulerCycle();
    onRefresh();
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5 lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Interface-Aware Scheduling Decisions
              </h2>
              <p className="text-xs text-slate-400">
                Dynamic priority score, aging boost, predicted CPU vs GPU times, and placement rationale
              </p>
            </div>
            <button
              onClick={handleRunCycle}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Trigger Cycle
            </button>
          </div>

          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-[#0b1222]">
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Task</th>
                  <th className="py-2 pr-3">Dyn Priority</th>
                  <th className="py-2 pr-3">Wait (ms)</th>
                  <th className="py-2 pr-3">Pred CPU</th>
                  <th className="py-2 pr-3">Pred GPU</th>
                  <th className="py-2 pr-3">PCIe Est</th>
                  <th className="py-2 pr-3">Selected</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Math</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {tasks.map((t) => (
                  <tr
                    key={t.task_id}
                    onClick={() => setSelectedTaskId(t.task_id)}
                    className={`cursor-pointer transition-colors ${
                      activeTask?.task_id === t.task_id
                        ? "bg-cyan-950/30"
                        : "hover:bg-slate-900/50"
                    }`}
                  >
                    <td className="py-2.5 pr-3">
                      <div className="font-mono text-cyan-300">{t.task_id}</div>
                      <div className="text-[11px] text-slate-400">{t.name}</div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono">
                      <span className="font-semibold text-slate-100">
                        {t.dynamic_priority_score.toFixed(1)}
                      </span>
                      <div className="text-[10px] text-slate-400">
                        base {t.base_priority_score.toFixed(1)} + age{" "}
                        {t.aging_boost.toFixed(1)}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {t.waiting_time_ms.toFixed(1)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-blue-300">
                      {t.predicted_cpu_time_ms != null
                        ? `${t.predicted_cpu_time_ms.toFixed(2)} ms`
                        : "—"}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-emerald-300">
                      {t.predicted_gpu_time_ms != null
                        ? `${t.predicted_gpu_time_ms.toFixed(2)} ms`
                        : "N/A"}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-amber-300">
                      {t.estimated_transfer_time_ms != null
                        ? `${t.estimated_transfer_time_ms.toFixed(2)} ms`
                        : "—"}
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
                    <td className="py-2.5 pr-3">
                      {onViewCalculation && (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onViewCalculation(t.task_id);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-200 hover:bg-cyan-500/20"
                        >
                          <Calculator className="h-3 w-3" /> View Calculation
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {activeTask && (
            <div className="mt-4 rounded-lg border border-slate-800 bg-[#070c18] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-xs text-cyan-300">
                  Decision Explanation — {activeTask.task_id}
                </span>
                {activeTask.starvation_protected && (
                  <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] text-amber-300">
                    <ShieldCheck className="h-3 w-3" /> Starvation Protection Activated
                  </span>
                )}
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-200">
                {activeTask.scheduling_decision_reason ||
                  "Waiting for next scheduling dispatch evaluation."}
              </p>

              {activeTask.priority_history &&
                activeTask.priority_history.length > 0 && (
                  <div className="mt-4 h-40">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={activeTask.priority_history}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis
                          dataKey="wait_ms"
                          stroke="#64748b"
                          fontSize={10}
                          tickFormatter={(v) => `${v}ms`}
                        />
                        <YAxis domain={[0, 100]} stroke="#64748b" fontSize={10} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            borderColor: "#1e293b",
                            color: "#e2e8f0",
                          }}
                        />
                        <Legend />
                        <Line
                          type="monotone"
                          dataKey="score"
                          name="Dynamic Priority"
                          stroke="#06b6d4"
                          strokeWidth={2}
                        />
                        <Line
                          type="monotone"
                          dataKey="aging_boost"
                          name="Aging Boost"
                          stroke="#f59e0b"
                          strokeWidth={2}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
          <div className="mb-4 flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-400" />
            <h2 className="text-base font-semibold text-slate-100">
              Priority & Aging Parameters
            </h2>
          </div>
          <div className="space-y-3 text-xs">
            {[
              ["w_ml_priority", "ML Priority Weight"],
              ["w_deadline_urgency", "Deadline Urgency Weight"],
              ["w_latency_sensitivity", "Latency Sensitivity Weight"],
              ["w_service_class", "Service Class Weight"],
              ["aging_rate_per_sec", "Aging Rate (pts/sec)"],
              ["max_aging_boost", "Max Aging Boost (pts)"],
              ["max_wait_threshold_sec", "Max-Wait Threshold (sec)"],
              ["starvation_boost", "Starvation Protection Boost"],
            ].map(([key, label]) => (
              <div key={key}>
                <label className="mb-1 flex justify-between text-slate-400">
                  <span>{label}</span>
                  <span className="font-mono text-cyan-300">
                    {String(cfg[key as keyof SchedulerConfig] ?? "")}
                  </span>
                </label>
                <input
                  type="number"
                  step="0.05"
                  value={Number(cfg[key as keyof SchedulerConfig] ?? 0)}
                  onChange={(e) =>
                    setCfg((prev) => ({
                      ...prev,
                      [key]: Number(e.target.value),
                    }))
                  }
                  className="w-full rounded border border-slate-700 bg-[#070c18] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-500 focus:outline-none"
                />
              </div>
            ))}

            <button
              onClick={handleSaveConfig}
              disabled={saving}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-3 py-2 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? "Saving..." : "Apply Parameters"}
            </button>
            {msg && <p className="text-xs text-cyan-300">{msg}</p>}
          </div>
        </div>
      </div>
    </div>
  );
}
