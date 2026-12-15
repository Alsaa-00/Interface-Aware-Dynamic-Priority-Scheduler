import React, { useState } from "react";
import { Brain, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PriorityBadge } from "../components/StatusBadges";
import { iadpsApi } from "../services/api";
import type { MLStatusResponse, TaskRecord } from "../types/iadps";

export function MlPage({
  mlStatus,
  tasks,
  onRefresh,
}: {
  mlStatus: MLStatusResponse | null;
  tasks: TaskRecord[];
  onRefresh: () => void;
}) {
  const [selectedModel, setSelectedModel] = useState<
    "cpu_time_regressor" | "gpu_time_regressor" | "priority_agent" | "latency_sensitivity_agent"
  >("cpu_time_regressor");
  const [retraining, setRetraining] = useState(false);

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      await iadpsApi.retrainMl(42);
      onRefresh();
    } finally {
      setRetraining(false);
    }
  };

  const models = mlStatus?.models;
  const cpuM = models?.cpu_time_regressor?.metrics;
  const gpuM = models?.gpu_time_regressor?.metrics;
  const prioM = models?.priority_agent?.metrics;
  const latM = models?.latency_sensitivity_agent?.metrics;

  const featureImportances =
    selectedModel === "cpu_time_regressor"
      ? cpuM?.feature_importances ?? []
      : selectedModel === "gpu_time_regressor"
      ? gpuM?.feature_importances ?? []
      : selectedModel === "priority_agent"
      ? prioM?.feature_importances ?? []
      : latM?.feature_importances ?? [];

  const completedTasks = tasks.filter(
    (t) => t.status === "COMPLETED" && t.actual_execution_time_ms != null
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="flex items-start gap-3">
          <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-2.5 text-cyan-400">
            <Brain className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Random Forest Prediction Engine & Intelligent Agents
            </h2>
            <p className="text-xs text-slate-400">
              Version: <span className="font-mono text-cyan-300">{mlStatus?.model_version ?? "N/A"}</span> • Status:{" "}
              <span className="text-emerald-300">{mlStatus?.training_status ?? "UNTRAINED"}</span> •{" "}
              {mlStatus?.total_samples ?? 0} real measured samples ({mlStatus?.gpu_measured_samples ?? 0} CUDA GPU)
            </p>
            {mlStatus?.leakage_prevention && (
              <p className="mt-1 text-[11px] text-slate-400">
                {mlStatus.leakage_prevention}
              </p>
            )}
          </div>
        </div>
        <button
          onClick={handleRetrain}
          disabled={retraining}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-4 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${retraining ? "animate-spin" : ""}`} />
          {retraining ? "Retraining..." : "Retrain on Measured Dataset"}
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <p className="text-xs font-semibold uppercase text-blue-300">
            CPU Time Regressor
          </p>
          <p className="mt-1 text-[11px] text-slate-400">RandomForestRegressor</p>
          {cpuM ? (
            <div className="mt-3 space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Test MAE:</span>
                <span className="text-slate-100">{cpuM.mae_ms} ms</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Test RMSE:</span>
                <span className="text-slate-100">{cpuM.rmse_ms} ms</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Test R²:</span>
                <span className="text-cyan-300">{cpuM.r2_score}</span>
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-500">Not trained</p>
          )}
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <p className="text-xs font-semibold uppercase text-emerald-300">
            GPU Time Regressor
          </p>
          <p className="mt-1 text-[11px] text-slate-400">RandomForestRegressor</p>
          {gpuM ? (
            <div className="mt-3 space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Test MAE:</span>
                <span className="text-slate-100">{gpuM.mae_ms} ms</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Test RMSE:</span>
                <span className="text-slate-100">{gpuM.rmse_ms} ms</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Test R²:</span>
                <span className="text-cyan-300">{gpuM.r2_score}</span>
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-amber-400">No CUDA measurements</p>
          )}
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <p className="text-xs font-semibold uppercase text-cyan-300">
            Agent 1: Priority Classifier
          </p>
          <p className="mt-1 text-[11px] text-slate-400">
            RandomForestClassifier (High/Med/Low)
          </p>
          {prioM ? (
            <div className="mt-3 space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Accuracy:</span>
                <span className="text-emerald-300">
                  {(prioM.accuracy * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Precision (W):</span>
                <span className="text-slate-100">
                  {(prioM.precision_weighted * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">F1 Score (W):</span>
                <span className="text-cyan-300">
                  {(prioM.f1_weighted * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-500">Not trained</p>
          )}
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4">
          <p className="text-xs font-semibold uppercase text-amber-300">
            Agent 2: Latency Sensitivity
          </p>
          <p className="mt-1 text-[11px] text-slate-400">
            RandomForestClassifier (0 / 1)
          </p>
          {latM ? (
            <div className="mt-3 space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Accuracy:</span>
                <span className="text-emerald-300">
                  {(latM.accuracy * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">F1 Score:</span>
                <span className="text-slate-100">
                  {(latM.f1_score * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">ROC-AUC:</span>
                <span className="text-cyan-300">
                  {latM.roc_auc != null ? latM.roc_auc.toFixed(3) : "N/A"}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-500">Not trained</p>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-slate-100">
            Feature Importance Visualization
          </h3>
          <select
            value={selectedModel}
            onChange={(e) =>
              setSelectedModel(e.target.value as typeof selectedModel)
            }
            className="rounded-lg border border-slate-700 bg-[#070c18] px-3 py-1.5 text-xs text-slate-200"
          >
            <option value="cpu_time_regressor">CPU Time Regressor</option>
            <option value="gpu_time_regressor">GPU Time Regressor</option>
            <option value="priority_agent">Agent 1: Priority Classifier</option>
            <option value="latency_sensitivity_agent">
              Agent 2: Latency Sensitivity
            </option>
          </select>
        </div>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={featureImportances.slice(0, 10)}
              layout="vertical"
              margin={{ left: 40, right: 20 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis type="number" stroke="#64748b" fontSize={11} />
              <YAxis
                type="category"
                dataKey="label"
                width={150}
                stroke="#94a3b8"
                fontSize={11}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#1e293b",
                  color: "#e2e8f0",
                }}
              />
              <Bar dataKey="importance" name="Importance" fill="#06b6d4" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <h3 className="mb-3 text-sm font-semibold text-slate-100">
          Predicted vs Actual Task Runtime Error
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Task ID</th>
                <th className="py-2 pr-3">Predicted Priority</th>
                <th className="py-2 pr-3">Pred CPU (ms)</th>
                <th className="py-2 pr-3">Pred GPU (ms)</th>
                <th className="py-2 pr-3">Device</th>
                <th className="py-2 pr-3">Actual Time (ms)</th>
                <th className="py-2 pr-3">Abs Error (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {completedTasks.slice(0, 15).map((t) => {
                const predChosen =
                  t.selected_device === "GPU"
                    ? t.predicted_gpu_time_ms
                    : t.predicted_cpu_time_ms;
                const err =
                  predChosen != null && t.actual_execution_time_ms != null
                    ? Math.abs(t.actual_execution_time_ms - predChosen)
                    : null;
                return (
                  <tr key={t.task_id}>
                    <td className="py-2 pr-3 font-mono text-cyan-300">
                      {t.task_id}
                    </td>
                    <td className="py-2 pr-3">
                      <PriorityBadge
                        label={t.predicted_priority_class}
                        confidence={t.priority_confidence}
                      />
                    </td>
                    <td className="py-2 pr-3 font-mono text-blue-300">
                      {t.predicted_cpu_time_ms?.toFixed(2) ?? "—"}
                    </td>
                    <td className="py-2 pr-3 font-mono text-emerald-300">
                      {t.predicted_gpu_time_ms?.toFixed(2) ?? "N/A"}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-200">
                      {t.selected_device}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-100">
                      {t.actual_execution_time_ms?.toFixed(2)}
                    </td>
                    <td className="py-2 pr-3 font-mono text-amber-300">
                      {err != null ? err.toFixed(2) : "—"}
                    </td>
                  </tr>
                );
              })}
              {completedTasks.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    Submit and complete tasks to compare ML predictions against real measured execution times.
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
