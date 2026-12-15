import React, { useEffect, useState } from "react";
import { Calculator, RefreshCw } from "lucide-react";
import { MathCalculationPanel } from "../components/MathCalculationPanel";
import { iadpsApi } from "../services/api";
import type { TaskRecord } from "../types/iadps";

export function MathDecisionPage({
  tasks,
  selectedTaskId,
  onSelectTaskId,
  onRefresh,
}: {
  tasks: TaskRecord[];
  selectedTaskId: string;
  onSelectTaskId: (taskId: string) => void;
  onRefresh: () => void;
}) {
  const [liveTask, setLiveTask] = useState<TaskRecord | null>(null);

  useEffect(() => {
    if (!selectedTaskId && tasks.length > 0) {
      onSelectTaskId(tasks[0].task_id);
    }
  }, [tasks, selectedTaskId, onSelectTaskId]);

  const activeTask =
    tasks.find((t) => t.task_id === selectedTaskId) || liveTask || tasks[0] || null;

  useEffect(() => {
    if (!selectedTaskId) return;
    iadpsApi
      .getTaskCalculation(selectedTaskId)
      .then((res) => {
        if (res?.task_id) {
          setLiveTask((prev) => {
            const found = tasks.find((t) => t.task_id === res.task_id);
            if (!found) return prev;
            return {
              ...found,
              math_breakdown: res.math_breakdown ?? found.math_breakdown,
              dynamic_priority_score:
                res.dynamic_priority_score ?? found.dynamic_priority_score,
              waiting_time_ms: res.waiting_time_ms ?? found.waiting_time_ms,
              aging_boost: res.aging_boost ?? found.aging_boost,
            };
          });
        }
      })
      .catch(() => {});
  }, [selectedTaskId, tasks]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="flex items-center gap-3">
          <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-2.5 text-cyan-400">
            <Calculator className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Mathematical Decision Engine
            </h2>
            <p className="text-xs text-slate-400">
              Live backend substitutions for Random Forest predictions, deadline slack & urgency, CPU/GPU placement cost, dynamic priority, and aging
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={activeTask?.task_id || ""}
            onChange={(e) => onSelectTaskId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#070c18] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
          >
            {tasks.map((t) => (
              <option key={t.task_id} value={t.task_id}>
                {t.task_id} — {t.name} ({t.status}, P={t.dynamic_priority_score.toFixed(1)})
              </option>
            ))}
          </select>

          <button
            onClick={async () => {
              await iadpsApi.runSchedulerCycle();
              onRefresh();
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Recalculate Cycle
          </button>
        </div>
      </div>

      {activeTask ? (
        <MathCalculationPanel task={activeTask} />
      ) : (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#0b1222] py-16 text-slate-400">
          <Calculator className="mb-2 h-8 w-8 text-cyan-500/50" />
          <p className="text-sm">
            No tasks available yet. Submit a task on Workload Management to inspect live mathematical scheduling calculations.
          </p>
        </div>
      )}
    </div>
  );
}
