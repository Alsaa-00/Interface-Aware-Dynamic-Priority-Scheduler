import React from "react";
import { Download, History } from "lucide-react";
import { iadpsApi } from "../services/api";
import type { ExperimentRecord } from "../types/iadps";

export function ExperimentsPage({
  experiments,
  onSelectForCompare,
}: {
  experiments: ExperimentRecord[];
  onSelectForCompare: (exp: ExperimentRecord) => void;
}) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800/80 bg-[#0b1222] p-5">
        <div className="flex items-center gap-3">
          <div className="rounded-lg border border-blue-500/30 bg-blue-500/10 p-2.5 text-blue-400">
            <History className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Experiment History & Reproducibility Archive
            </h2>
            <p className="text-xs text-slate-400">
              All benchmark runs saved to SQLite with random seeds, hardware configuration, and ML model version
            </p>
          </div>
        </div>
        <a
          href={iadpsApi.getExportCsvUrl()}
          download="iadps_experiments.csv"
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-4 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
        >
          <Download className="h-3.5 w-3.5" />
          Export All CSV
        </a>
      </div>

      <div className="space-y-4">
        {experiments.map((exp) => (
          <div
            key={exp.experiment_id}
            className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm font-semibold text-cyan-300">
                    {exp.experiment_id}
                  </span>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                      exp.mode === "SIMULATED"
                        ? "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                        : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                    }`}
                  >
                    {exp.mode}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  {new Date(exp.created_at).toLocaleString()} • Workload:{" "}
                  {exp.workload_size} tasks • Seed: {exp.seed} • Hardware:{" "}
                  {exp.hardware_config.gpu_name} ({exp.hardware_config.cpu_cores}{" "}
                  CPU cores) • Model: {exp.model_version}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => onSelectForCompare(exp)}
                  className="rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-500/40"
                >
                  View Charts
                </button>
                <a
                  href={iadpsApi.getExportCsvUrl(exp.experiment_id)}
                  download={`${exp.experiment_id}.csv`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-200 hover:bg-cyan-500/25"
                >
                  <Download className="h-3.5 w-3.5" /> CSV
                </a>
              </div>
            </div>

            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="text-slate-400">
                    <th className="py-1.5 pr-3">Algorithm</th>
                    <th className="py-1.5 pr-3">Avg Wait</th>
                    <th className="py-1.5 pr-3">Avg Turnaround</th>
                    <th className="py-1.5 pr-3">Deadline Miss %</th>
                    <th className="py-1.5 pr-3">Throughput</th>
                    <th className="py-1.5 pr-3">Fairness</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/50 font-mono">
                  {exp.results.map((r) => (
                    <tr key={r.algorithm}>
                      <td className="py-1.5 pr-3 font-sans font-medium text-slate-200">
                        {r.algorithm}
                      </td>
                      <td className="py-1.5 pr-3 text-slate-300">
                        {r.avg_waiting_time_ms.toFixed(2)} ms
                      </td>
                      <td className="py-1.5 pr-3 text-slate-300">
                        {r.avg_turnaround_time_ms.toFixed(2)} ms
                      </td>
                      <td className="py-1.5 pr-3 text-rose-300">
                        {r.deadline_miss_ratio_pct}%
                      </td>
                      <td className="py-1.5 pr-3 text-emerald-300">
                        {r.throughput_tps.toFixed(2)} /s
                      </td>
                      <td className="py-1.5 pr-3 text-cyan-300">
                        {r.fairness_index.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}

        {experiments.length === 0 && (
          <div className="rounded-xl border border-dashed border-slate-800 bg-[#0b1222] py-12 text-center text-sm text-slate-500">
            No experiments recorded yet. Run a comparison on the Performance Comparison page.
          </div>
        )}
      </div>
    </div>
  );
}
