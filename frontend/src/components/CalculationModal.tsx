import React from "react";
import { ArrowUpRight, Calculator, X } from "lucide-react";
import { MathCalculationPanel } from "./MathCalculationPanel";
import type { TaskRecord } from "../types/iadps";

export function CalculationModal({
  task,
  onClose,
  onOpenFullEngine,
}: {
  task: TaskRecord | null;
  onClose: () => void;
  onOpenFullEngine?: (taskId: string) => void;
}) {
  if (!task) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-cyan-500/30 bg-[#080e1c] shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Calculator className="h-5 w-5 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Mathematical Decision Engine — Step-by-Step Calculation ({task.task_id})
            </h2>
          </div>
          <div className="flex items-center gap-2">
            {onOpenFullEngine && (
              <button
                onClick={() => {
                  onOpenFullEngine(task.task_id);
                  onClose();
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
              >
                Open Full Engine View <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              onClick={onClose}
              aria-label="Close calculation panel"
              className="rounded-lg border border-slate-700 bg-slate-800/70 p-1.5 text-slate-300 hover:bg-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
        <div className="overflow-y-auto p-5">
          <MathCalculationPanel task={task} />
        </div>
      </div>
    </div>
  );
}
