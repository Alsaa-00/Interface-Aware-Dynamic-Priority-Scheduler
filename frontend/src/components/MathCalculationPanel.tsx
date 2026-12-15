import React from "react";
import {
  Activity,
  Brain,
  Calculator,
  CheckCircle2,
  Clock,
  Cpu,
  Gauge,
  ShieldCheck,
  Timer,
  Zap,
} from "lucide-react";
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
import {
  DeviceBadge,
  LatencyBadge,
  PriorityBadge,
  TaskStatusBadge,
} from "./StatusBadges";
import type { TaskRecord } from "../types/iadps";

function fmt(val: number | null | undefined, suffix = "", digits = 3): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return "Not available";
  }
  return `${val.toFixed(digits)}${suffix}`;
}

export function MathCalculationPanel({ task }: { task: TaskRecord }) {
  const bd = task.math_breakdown;
  const ml = bd?.ml;
  const pd = bd?.priority_and_deadline;
  const ra = bd?.resource_allocation;

  const evalTimeDisplay = pd?.evaluated_at_iso
    ? new Date(pd.evaluated_at_iso).toLocaleTimeString()
    : "Not available";

  const selectedDevice = ra?.selected_device ?? task.selected_device;

  return (
    <div className="space-y-5">
      {/* Header Summary */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyan-500/25 bg-[#070d1b] p-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-sm font-semibold text-cyan-300">
              {task.task_id}
            </span>
            <span className="text-sm font-medium text-slate-200">
              {task.name}
            </span>
            <TaskStatusBadge status={task.status} />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Workload: <strong className="text-slate-200">{task.workload_type}</strong> • Service Class:{" "}
            <strong className="text-slate-200">{task.service_class}</strong> • Input:{" "}
            <strong className="text-slate-200">{task.input_size} × {task.batch_size}</strong> • Last Evaluated:{" "}
            <strong className="text-cyan-300">{evalTimeDisplay}</strong>
          </p>
        </div>
        <div className="flex items-center gap-3">
          {bd?.queue_rank != null && (
            <div className="rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 text-right">
              <div className="text-[10px] uppercase text-slate-400">Queue Rank</div>
              <div className="font-mono text-sm font-semibold text-cyan-300">
                #{bd.queue_rank}
                {bd.queue_size ? ` / ${bd.queue_size}` : ""}
              </div>
            </div>
          )}
          <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-right">
            <div className="text-[10px] uppercase text-cyan-300">P_dynamic</div>
            <div className="font-mono text-lg font-bold text-cyan-200">
              {task.dynamic_priority_score.toFixed(3)}
            </div>
          </div>
        </div>
      </div>

      {!bd && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 text-xs text-amber-200">
          Detailed intermediate breakdown is not available for this legacy task record. Submit a new task or run a scheduler cycle to capture live mathematical substitutions.
        </div>
      )}

      {/* 1. ML Prediction Panel & 2. Deadline Analysis Panel */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Panel 1: ML Prediction */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center gap-2">
            <Brain className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              1. ML Prediction Panel
            </h3>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-3">
              <div className="text-[11px] text-slate-400">RF Predicted Priority</div>
              <div className="mt-1.5">
                <PriorityBadge
                  label={task.predicted_priority_class}
                  confidence={task.priority_confidence}
                />
              </div>
              <div className="mt-1.5 font-mono text-[11px] text-slate-400">
                Confidence:{" "}
                <span className="text-slate-200">
                  {task.priority_confidence != null
                    ? `${(task.priority_confidence * 100).toFixed(1)}%`
                    : "Not available"}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-3">
              <div className="text-[11px] text-slate-400">Latency Sensitivity</div>
              <div className="mt-1.5">
                <LatencyBadge
                  sensitive={task.predicted_latency_sensitive}
                  confidence={task.latency_sensitivity_confidence}
                />
              </div>
              <div className="mt-1.5 font-mono text-[11px] text-slate-400">
                Confidence:{" "}
                <span className="text-slate-200">
                  {task.latency_sensitivity_confidence != null
                    ? `${(task.latency_sensitivity_confidence * 100).toFixed(1)}%`
                    : "Not available"}
                </span>
              </div>
            </div>
          </div>

          <div className="mt-3 rounded-lg border border-slate-800 bg-[#070c18] p-3 text-xs">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-slate-400">Random Forest Voting & Class Probabilities</span>
              <span className="font-mono text-[11px] text-cyan-300">
                {ml?.is_trained_rf
                  ? `${ml.priority_n_estimators ?? "Not available"} trees (${ml.model_version})`
                  : ml?.model_version ?? "Not available"}
              </span>
            </div>

            {task.priority_probabilities ? (
              <div className="space-y-1.5">
                {Object.entries(task.priority_probabilities).map(([cls, prob]) => {
                  const votes = ml?.priority_votes?.[cls];
                  return (
                    <div key={cls} className="space-y-0.5">
                      <div className="flex justify-between font-mono text-[11px]">
                        <span className="text-slate-300">{cls}</span>
                        <span className="text-slate-200">
                          {(prob * 100).toFixed(1)}%
                          {votes != null && ml?.priority_n_estimators
                            ? ` (${votes}/${ml.priority_n_estimators} trees)`
                            : ""}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-cyan-500"
                          style={{ width: `${Math.min(100, prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-slate-500">Not available</p>
            )}

            <div className="mt-2.5 border-t border-slate-800 pt-2 font-mono text-[11px] text-slate-400">
              Latency Agent Votes:{" "}
              <span className="text-slate-200">
                {ml?.latency_votes
                  ? Object.entries(ml.latency_votes)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(" | ")
                  : "Not available"}
              </span>
            </div>
          </div>
        </div>

        {/* Panel 2: Deadline Analysis */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center gap-2">
            <Timer className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              2. Deadline Analysis Panel
            </h3>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Evaluated At</div>
              <div className="mt-1 font-mono text-slate-200">{evalTimeDisplay}</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Deadline (D)</div>
              <div className="mt-1 font-mono text-slate-200">
                {fmt(pd?.deadline_ms ?? task.deadline_ms, " ms", 2)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Est. Exec (E_min)</div>
              <div className="mt-1 font-mono text-blue-300">
                {fmt(pd?.expected_exec_ms, " ms", 3)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Remaining Deadline (D_rem)</div>
              <div
                className={`mt-1 font-mono ${
                  (pd?.remaining_deadline_ms ?? 1) <= 0
                    ? "text-rose-400"
                    : "text-slate-100"
                }`}
              >
                {fmt(pd?.remaining_deadline_ms, " ms", 2)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Slack Time (S_slack)</div>
              <div
                className={`mt-1 font-mono ${
                  (pd?.raw_slack_ms ?? 1) <= 0 ? "text-rose-400" : "text-emerald-300"
                }`}
              >
                {fmt(pd?.raw_slack_ms, " ms", 2)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Normalized Urgency (U)</div>
              <div className="mt-1 font-mono font-semibold text-amber-300">
                {fmt(pd?.deadline_urgency, "", 4)}
              </div>
            </div>
          </div>

          <div className="mt-3 rounded-lg border border-slate-800 bg-[#070c18] p-3 font-mono text-[11px] leading-relaxed text-slate-300">
            <div className="text-cyan-300">Backend Deadline Urgency Formula:</div>
            {pd ? (
              <>
                <div>
                  D_rem = D − T_wait = {pd.deadline_ms.toFixed(2)} − {pd.wait_ms.toFixed(2)} ={" "}
                  <span className="text-slate-100">{pd.remaining_deadline_ms.toFixed(2)} ms</span>
                </div>
                <div>
                  S_slack = max(1, D_rem − E_min) = max(1, {pd.remaining_deadline_ms.toFixed(2)} −{" "}
                  {pd.expected_exec_ms.toFixed(3)}) ={" "}
                  <span className="text-slate-100">{pd.slack_ms.toFixed(2)} ms</span>
                </div>
                {pd.remaining_deadline_ms <= 0 ? (
                  <div className="text-rose-300">
                    D_rem ≤ 0 ⇒ U = 1.0000 (deadline expired)
                  </div>
                ) : (
                  <div>
                    U = clip(1 − exp(−2.8 · (E_min / D_rem)) + 0.25 / (1 + S_slack / 150), 0.05, 1.0)
                    <br />
                    {"  "}= clip(1 − exp(−2.8 · {pd.deadline_ratio.toFixed(4)}) + 0.25 / (1 +{" "}
                    {pd.slack_ms.toFixed(2)} / 150)) ={" "}
                    <span className="font-semibold text-amber-300">
                      {pd.deadline_urgency.toFixed(4)}
                    </span>
                  </div>
                )}
              </>
            ) : (
              <div className="text-slate-500">Not available</div>
            )}
          </div>
        </div>
      </div>

      {/* 3. CPU / GPU Resource Analysis */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Gauge className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              3. CPU / GPU Resource Analysis & Interface-Aware Placement
            </h3>
          </div>
          {selectedDevice && (
            <span className="text-xs text-slate-300">
              Selected: <DeviceBadge device={selectedDevice} mode={task.execution_mode} />
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {/* CPU Card */}
          <div
            className={`rounded-xl border p-4 ${
              selectedDevice === "CPU"
                ? "border-blue-500/60 bg-blue-950/20"
                : "border-slate-800 bg-[#070c18]"
            }`}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-blue-300">
                <Cpu className="h-4 w-4" /> Host CPU Evaluation
              </span>
              {selectedDevice === "CPU" && (
                <span className="rounded bg-blue-500/20 px-2 py-0.5 text-[10px] font-semibold text-blue-200">
                  SELECTED
                </span>
              )}
            </div>
            <div className="space-y-1.5 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">CPU Compatible / Slot Free:</span>
                <span className="text-slate-200">
                  {ra ? `${ra.cpu.cpu_compatible ? "Yes" : "No"} / ${ra.cpu.cpu_slot_available ? "Free" : "Busy"}` : "Not available"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">CPU Util / Active Tasks:</span>
                <span className="text-slate-200">
                  {ra ? `${ra.cpu.cpu_utilization_pct}% / ${ra.cpu.cpu_active_tasks}` : "Not available"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Predicted CPU Exec (T_pred_CPU):</span>
                <span className="text-blue-300">
                  {fmt(ra?.cpu.predicted_cpu_time_ms ?? task.predicted_cpu_time_ms, " ms", 3)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Queue Delay (T_queue_CPU):</span>
                <span className="text-slate-200">{fmt(ra?.cpu.cpu_queue_delay_ms, " ms", 3)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Contention Factor (k_CPU):</span>
                <span className="text-slate-200">{fmt(ra?.cpu.cpu_contention_factor, "×", 3)}</span>
              </div>
              <div className="flex justify-between border-t border-slate-800 pt-1.5 font-semibold">
                <span className="text-slate-300">Total Est. CPU Completion:</span>
                <span className="text-blue-300">
                  {fmt(ra?.cpu.estimated_cpu_completion_ms ?? task.estimated_cpu_completion_ms, " ms", 3)}
                </span>
              </div>
            </div>
          </div>

          {/* GPU Card */}
          <div
            className={`rounded-xl border p-4 ${
              selectedDevice === "GPU"
                ? "border-emerald-500/60 bg-emerald-950/20"
                : "border-slate-800 bg-[#070c18]"
            }`}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
                <Zap className="h-4 w-4" /> NVIDIA GPU Evaluation
              </span>
              {selectedDevice === "GPU" && (
                <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-200">
                  SELECTED
                </span>
              )}
            </div>
            <div className="space-y-1.5 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">CUDA Available / Compatible:</span>
                <span className="text-slate-200">
                  {ra
                    ? `${ra.gpu.cuda_available ? "Yes" : "No"} / ${ra.gpu.gpu_compatible ? "Yes" : "No"}`
                    : "Not available"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">VRAM Check (Req / Free):</span>
                <span
                  className={
                    ra?.gpu.vram_sufficient ? "text-emerald-300" : "text-rose-300"
                  }
                >
                  {ra
                    ? `${ra.gpu.required_vram_mb.toFixed(0)} MB / ${
                        ra.gpu.free_vram_mb != null
                          ? `${ra.gpu.free_vram_mb.toFixed(0)} MB`
                          : "Not available"
                      }`
                    : "Not available"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Predicted GPU Exec (T_pred_GPU):</span>
                <span className="text-emerald-300">
                  {fmt(ra?.gpu.predicted_gpu_time_ms ?? task.predicted_gpu_time_ms, " ms", 3)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">PCIe Data Transfer (T_xfer):</span>
                <span className="text-amber-300">
                  {fmt(ra?.gpu.estimated_transfer_time_ms ?? task.estimated_transfer_time_ms, " ms", 3)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Queue Delay / Contention:</span>
                <span className="text-slate-200">
                  {ra?.gpu.gpu_queue_delay_ms != null
                    ? `${ra.gpu.gpu_queue_delay_ms.toFixed(2)} ms / ${ra.gpu.gpu_contention_factor?.toFixed(2)}×`
                    : "Not available"}
                </span>
              </div>
              <div className="flex justify-between border-t border-slate-800 pt-1.5 font-semibold">
                <span className="text-slate-300">Total Est. GPU Completion:</span>
                <span className="text-emerald-300">
                  {fmt(ra?.gpu.estimated_gpu_completion_ms ?? task.estimated_gpu_completion_ms, " ms", 3)}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 4. Dynamic Priority Calculation & 5. Priority Aging */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Panel 4: Dynamic Priority Formula */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Calculator className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                4. Dynamic Priority Calculation
              </h3>
            </div>
            {pd && (
              <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-semibold text-cyan-200">
                Tier: {pd.priority_tier}
              </span>
            )}
          </div>

          <div className="mb-3 rounded-lg border border-cyan-500/20 bg-[#070c18] p-3 font-mono text-xs text-cyan-200">
            <div>P_dynamic = w1·P_ML + w2·U + w3·L + ws·S + w4·A</div>
            <div className="mt-1 text-[10px] text-slate-400">
              Backend scales normalized weights (w_ml, w_deadline, w_latency, w_service) to 60 pts max base + aging term A (w4 = 1.0), clamped at 100.
            </div>
          </div>

          {pd ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1.5 pr-2">Term</th>
                    <th className="py-1.5 pr-2">Input Score</th>
                    <th className="py-1.5 pr-2">Eff. Weight</th>
                    <th className="py-1.5 text-right">Contribution</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  <tr>
                    <td className="py-1.5 pr-2 font-sans text-slate-200">ML Priority (P_ML)</td>
                    <td className="py-1.5 pr-2 text-slate-300">{pd.ml_component.toFixed(4)}</td>
                    <td className="py-1.5 pr-2 text-slate-400">{pd.effective_weights.w1_ml.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-cyan-300">
                      +{pd.weighted_contributions.c_ml.toFixed(3)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-1.5 pr-2 font-sans text-slate-200">Deadline Urgency (U)</td>
                    <td className="py-1.5 pr-2 text-slate-300">{pd.deadline_urgency.toFixed(4)}</td>
                    <td className="py-1.5 pr-2 text-slate-400">{pd.effective_weights.w2_urgency.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-amber-300">
                      +{pd.weighted_contributions.c_urgency.toFixed(3)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-1.5 pr-2 font-sans text-slate-200">Latency Sens. (L)</td>
                    <td className="py-1.5 pr-2 text-slate-300">{pd.latency_component.toFixed(4)}</td>
                    <td className="py-1.5 pr-2 text-slate-400">{pd.effective_weights.w3_latency.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-blue-300">
                      +{pd.weighted_contributions.c_latency.toFixed(3)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-1.5 pr-2 font-sans text-slate-200">Service Class (S)</td>
                    <td className="py-1.5 pr-2 text-slate-300">{pd.service_component.toFixed(4)}</td>
                    <td className="py-1.5 pr-2 text-slate-400">{pd.effective_weights.ws_service.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-slate-300">
                      +{pd.weighted_contributions.c_service.toFixed(3)}
                    </td>
                  </tr>
                  <tr>
                    <td className="py-1.5 pr-2 font-sans text-slate-200">Priority Aging (A)</td>
                    <td className="py-1.5 pr-2 text-slate-300">{pd.aging_boost.toFixed(3)}</td>
                    <td className="py-1.5 pr-2 text-slate-400">{pd.effective_weights.w4_aging.toFixed(2)}</td>
                    <td className="py-1.5 text-right text-emerald-300">
                      +{pd.weighted_contributions.c_aging.toFixed(3)}
                    </td>
                  </tr>
                  <tr className="bg-cyan-950/25 font-semibold">
                    <td colSpan={3} className="py-2 pr-2 font-sans text-slate-100">
                      Final P_dynamic = min(100, {pd.base_priority_score.toFixed(3)} + {pd.aging_boost.toFixed(3)})
                    </td>
                    <td className="py-2 text-right text-cyan-200">
                      {pd.dynamic_priority_score.toFixed(3)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs text-slate-500">Not available</p>
          )}
        </div>

        {/* Panel 5: Priority Aging */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Clock className="h-4 w-4 text-amber-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                5. Priority Aging & Starvation Prevention
              </h3>
            </div>
            {task.starvation_protected && (
              <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                <ShieldCheck className="h-3 w-3" /> Starvation Protected
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Waiting Time</div>
              <div className="mt-1 font-mono text-slate-100">
                {task.waiting_time_ms.toFixed(1)} ms ({(task.waiting_time_ms / 1000).toFixed(2)} s)
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Aging Score (A)</div>
              <div className="mt-1 font-mono text-amber-300">
                +{task.aging_boost.toFixed(3)} pts
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Starvation Threshold</div>
              <div className="mt-1 font-mono text-slate-200">
                {pd ? `${pd.max_wait_threshold_sec} s (+${pd.starvation_boost})` : "Not available"}
              </div>
            </div>
          </div>

          {pd && (
            <div className="mt-3 rounded-lg border border-slate-800 bg-[#070c18] p-3 font-mono text-[11px] text-slate-300">
              <div>
                A_raw = T_wait_sec × α_age = {pd.wait_sec.toFixed(3)} × {pd.aging_rate_per_sec} ={" "}
                {pd.raw_aging.toFixed(3)}
              </div>
              <div>
                A_bounded = min(A_raw, {pd.max_aging_boost}) ={" "}
                {Math.min(pd.raw_aging, pd.max_aging_boost).toFixed(3)}
                {pd.starvation_protected ? ` + ${pd.starvation_boost} (starvation boost)` : ""}
                {pd.guard_applied ? ` [guarded ≤ ${(pd.max_aging_boost * 0.75).toFixed(2)}]` : ""}
                {" ⇒ "}
                <span className="font-semibold text-amber-300">A = {pd.aging_boost.toFixed(3)}</span>
              </div>
            </div>
          )}

          <div className="mt-3 h-36">
            {task.priority_history && task.priority_history.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={task.priority_history}>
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
                    name="P_dynamic"
                    stroke="#06b6d4"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="aging_boost"
                    name="Aging (A)"
                    stroke="#f59e0b"
                    strokeWidth={2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center rounded border border-dashed border-slate-800 text-xs text-slate-500">
                Priority aging history not available yet
              </div>
            )}
          </div>
        </div>
      </div>

      {/* 6. Final Scheduling Decision & 7. Step-by-Step Substitutions */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              6. Final Scheduling Decision
            </h3>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Selected Resource</div>
              <div className="mt-1">
                <DeviceBadge device={selectedDevice ?? null} mode={task.execution_mode} />
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Allocation Status</div>
              <div className="mt-1">
                <TaskStatusBadge status={task.status} />
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#070c18] p-2.5">
              <div className="text-[11px] text-slate-400">Actual Execution</div>
              <div className="mt-1 font-mono text-slate-100">
                {fmt(task.actual_execution_time_ms, " ms", 2)}
              </div>
            </div>
          </div>
          <div className="mt-3 rounded-lg border border-slate-800 bg-[#070c18] p-3 text-xs leading-relaxed text-slate-200">
            <span className="font-semibold text-cyan-300">Decision Rationale: </span>
            {ra?.reason || task.scheduling_decision_reason || "Not available"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <div className="mb-3 flex items-center gap-2">
            <Activity className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              7. Step-by-Step Mathematical Substitution
            </h3>
          </div>
          {pd ? (
            <div className="space-y-2 rounded-lg border border-slate-800 bg-[#070c18] p-3 font-mono text-[11px] leading-relaxed text-slate-300">
              <div>
                <span className="text-cyan-300">Step 1 (ML Priority):</span> P_ML = base({pd.ml_priority_label}) × (0.75 + 0.25 × {pd.ml_confidence.toFixed(4)}) = {pd.ml_priority_base.toFixed(2)} × {(0.75 + 0.25 * pd.ml_confidence).toFixed(4)} ={" "}
                <span className="text-slate-100">{pd.ml_component.toFixed(4)}</span>
              </div>
              <div>
                <span className="text-cyan-300">Step 2 (Deadline Urgency):</span> U ={" "}
                <span className="text-slate-100">{pd.deadline_urgency.toFixed(4)}</span> (D_rem = {pd.remaining_deadline_ms.toFixed(1)} ms, S_slack = {pd.slack_ms.toFixed(1)} ms)
              </div>
              <div>
                <span className="text-cyan-300">Step 3 (Latency Sensitivity):</span> L ={" "}
                <span className="text-slate-100">{pd.latency_component.toFixed(4)}</span> (sensitive = {pd.latency_sensitive}, conf = {pd.latency_confidence.toFixed(4)})
              </div>
              <div>
                <span className="text-cyan-300">Step 4 (Service & Category):</span> S = min(1, {pd.service_base.toFixed(2)} × {pd.category_weight.toFixed(2)}) ={" "}
                <span className="text-slate-100">{pd.service_component.toFixed(4)}</span>
              </div>
              <div>
                <span className="text-cyan-300">Step 5 (Weighted Sum + Aging):</span>
                <br />
                P_dynamic = min(100, ({pd.effective_weights.w1_ml.toFixed(2)} × {pd.ml_component.toFixed(4)}) + ({pd.effective_weights.w2_urgency.toFixed(2)} × {pd.deadline_urgency.toFixed(4)}) + ({pd.effective_weights.w3_latency.toFixed(2)} × {pd.latency_component.toFixed(4)}) + ({pd.effective_weights.ws_service.toFixed(2)} × {pd.service_component.toFixed(4)}) + (1.00 × {pd.aging_boost.toFixed(3)}))
                <br />
                {"          "}= min(100, {pd.weighted_contributions.c_ml.toFixed(3)} + {pd.weighted_contributions.c_urgency.toFixed(3)} + {pd.weighted_contributions.c_latency.toFixed(3)} + {pd.weighted_contributions.c_service.toFixed(3)} + {pd.weighted_contributions.c_aging.toFixed(3)}) ={" "}
                <span className="font-bold text-cyan-200">{pd.dynamic_priority_score.toFixed(3)}</span>
              </div>
              {ra && (
                <div>
                  <span className="text-cyan-300">Step 6 (CPU vs GPU Completion):</span>
                  <br />
                  T_CPU = {ra.cpu.cpu_queue_delay_ms.toFixed(2)} + ({ra.cpu.predicted_cpu_time_ms.toFixed(2)} × {ra.cpu.cpu_contention_factor.toFixed(2)}) ={" "}
                  <span className="text-blue-300">{ra.cpu.estimated_cpu_completion_ms.toFixed(2)} ms</span>
                  <br />
                  T_GPU ={" "}
                  {ra.gpu.estimated_gpu_completion_ms != null && ra.gpu.gpu_queue_delay_ms != null && ra.gpu.predicted_gpu_time_ms != null && ra.gpu.gpu_contention_factor != null
                    ? `${ra.gpu.gpu_queue_delay_ms.toFixed(2)} + ${ra.gpu.estimated_transfer_time_ms.toFixed(2)} + (${ra.gpu.predicted_gpu_time_ms.toFixed(2)} × ${ra.gpu.gpu_contention_factor.toFixed(2)}) = ${ra.gpu.estimated_gpu_completion_ms.toFixed(2)} ms`
                    : "Not available / GPU infeasible"}
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-slate-500">Not available</div>
          )}
        </div>
      </div>
    </div>
  );
}
