import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  Brain,
  Calculator,
  Cpu,
  GitBranch,
  History,
  Layers,
  Wifi,
  WifiOff,
  Zap,
} from "lucide-react";
import { CalculationModal } from "./components/CalculationModal";
import { useLiveIADPS } from "./hooks/useLiveIADPS";
import { ComparisonPage } from "./pages/ComparisonPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { GpuPage } from "./pages/GpuPage";
import { MathDecisionPage } from "./pages/MathDecisionPage";
import { MlPage } from "./pages/MlPage";
import { OverviewPage } from "./pages/OverviewPage";
import { SchedulerPage } from "./pages/SchedulerPage";
import { WorkloadPage } from "./pages/WorkloadPage";
import type { ExperimentRecord } from "./types/iadps";

type PageKey =
  | "overview"
  | "workload"
  | "scheduler"
  | "math"
  | "gpu"
  | "ml"
  | "comparison"
  | "experiments";

const NAV_ITEMS: {
  key: PageKey;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { key: "overview", label: "Overview Dashboard", icon: Activity },
  { key: "workload", label: "Workload Management", icon: Layers },
  { key: "scheduler", label: "Scheduler Visualization", icon: GitBranch },
  { key: "math", label: "Mathematical Decision Engine", icon: Calculator },
  { key: "gpu", label: "NVIDIA GPU Monitoring", icon: Zap },
  { key: "ml", label: "ML Prediction", icon: Brain },
  { key: "comparison", label: "Performance Comparison", icon: BarChart3 },
  { key: "experiments", label: "Experiment History", icon: History },
];

export function App() {
  const [activePage, setActivePage] = useState<PageKey>("overview");
  const [selectedExperiment, setSelectedExperiment] =
    useState<ExperimentRecord | null>(null);
  const [selectedMathTaskId, setSelectedMathTaskId] = useState<string>("");
  const [modalTaskId, setModalTaskId] = useState<string | null>(null);

  const {
    schedulerStatus,
    gpuStatus,
    tasks,
    telemetry,
    mlStatus,
    experiments,
    wsConnected,
    backendError,
    refreshAll,
  } = useLiveIADPS();

  const currentExperiment = selectedExperiment ?? experiments[0] ?? null;

  return (
    <div className="flex min-h-screen bg-[#050912] text-slate-100">
      {/* Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-[#080e1c] md:flex">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-blue-600 to-cyan-500 shadow">
            <Cpu className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-wide text-slate-100">
              IADPS
            </h1>
            <p className="text-[11px] text-cyan-400">
              CPU–GPU Dynamic Scheduler
            </p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.key;
            return (
              <button
                key={item.key}
                onClick={() => setActivePage(item.key)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-xs font-medium transition-colors ${
                  active
                    ? "border border-cyan-500/30 bg-cyan-500/15 text-cyan-200"
                    : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/80 p-4 text-[11px] text-slate-400">
          <div className="flex items-center justify-between">
            <span>Live Telemetry</span>
            <span
              className={`inline-flex items-center gap-1 ${
                wsConnected ? "text-emerald-400" : "text-amber-400"
              }`}
            >
              {wsConnected ? (
                <>
                  <Wifi className="h-3 w-3" /> WS Connected
                </>
              ) : (
                <>
                  <WifiOff className="h-3 w-3" /> Polling
                </>
              )}
            </span>
          </div>
          <div className="mt-1.5 truncate text-slate-500">
            GPU:{" "}
            {gpuStatus?.cuda_available
              ? gpuStatus.primary_gpu?.name
              : "Unavailable (CPU Mode)"}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#080e1c]/90 px-6 py-3.5 backdrop-blur">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              {NAV_ITEMS.find((n) => n.key === activePage)?.label}
            </h2>
            <p className="text-xs text-slate-400">
              Interface-Aware & Priority-Aware Dynamic Scheduling Framework
            </p>
          </div>

          {/* Mobile navigation */}
          <div className="flex items-center gap-2 md:hidden">
            <select
              value={activePage}
              onChange={(e) => setActivePage(e.target.value as PageKey)}
              className="rounded-lg border border-slate-700 bg-[#0b1222] px-2.5 py-1.5 text-xs text-slate-200"
            >
              {NAV_ITEMS.map((item) => (
                <option key={item.key} value={item.key}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>

          <div className="hidden items-center gap-3 text-xs md:flex">
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-slate-300">
              CPU:{" "}
              <strong className="text-blue-300">
                {schedulerStatus?.resources.summary.cpu_utilization_pct ?? 0}%
              </strong>
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-slate-300">
              CUDA GPU:{" "}
              <strong
                className={
                  gpuStatus?.cuda_available
                    ? "text-emerald-300"
                    : "text-amber-300"
                }
              >
                {gpuStatus?.cuda_available
                  ? `${gpuStatus.primary_gpu?.gpu_utilization_pct ?? 0}%`
                  : "Offline"}
              </strong>
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-slate-300">
              ML:{" "}
              <strong className="text-cyan-300">
                {mlStatus?.is_trained ? "RandomForest Ready" : "Fallback"}
              </strong>
            </span>
          </div>
        </header>

        <main className="flex-1 p-6">
          {backendError && (
            <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
              Backend connection notice: {backendError}
            </div>
          )}

          {activePage === "overview" && (
            <OverviewPage
              schedulerStatus={schedulerStatus}
              gpuStatus={gpuStatus}
              tasks={tasks}
              telemetry={telemetry}
              onViewCalculation={(taskId) => setModalTaskId(taskId)}
            />
          )}
          {activePage === "workload" && (
            <WorkloadPage
              tasks={tasks}
              onRefresh={refreshAll}
              onViewCalculation={(taskId) => setModalTaskId(taskId)}
            />
          )}
          {activePage === "scheduler" && (
            <SchedulerPage
              tasks={tasks}
              schedulerStatus={schedulerStatus}
              onRefresh={refreshAll}
              onViewCalculation={(taskId) => setModalTaskId(taskId)}
            />
          )}
          {activePage === "math" && (
            <MathDecisionPage
              tasks={tasks}
              selectedTaskId={selectedMathTaskId}
              onSelectTaskId={setSelectedMathTaskId}
              onRefresh={refreshAll}
            />
          )}
          {activePage === "gpu" && (
            <GpuPage
              gpuStatus={gpuStatus}
              tasks={tasks}
              telemetry={telemetry}
            />
          )}
          {activePage === "ml" && (
            <MlPage
              mlStatus={mlStatus}
              tasks={tasks}
              onRefresh={refreshAll}
            />
          )}
          {activePage === "comparison" && (
            <ComparisonPage
              latestExperiment={currentExperiment}
              onExperimentCompleted={(exp) => {
                setSelectedExperiment(exp);
                refreshAll();
              }}
            />
          )}
          {activePage === "experiments" && (
            <ExperimentsPage
              experiments={experiments}
              onSelectForCompare={(exp) => {
                setSelectedExperiment(exp);
                setActivePage("comparison");
              }}
            />
          )}
        </main>
      </div>

      <CalculationModal
        task={modalTaskId ? tasks.find((t) => t.task_id === modalTaskId) ?? null : null}
        onClose={() => setModalTaskId(null)}
        onOpenFullEngine={(taskId) => {
          setSelectedMathTaskId(taskId);
          setActivePage("math");
        }}
      />
    </div>
  );
}

export default App;
