import React from "react";
import {
  Cpu,
  Zap,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Loader2,
  XCircle,
} from "lucide-react";
import type {
  DeviceType,
  ExecutionMode,
  PriorityLabel,
  TaskStatus,
} from "../types/iadps";

export function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  accent = "cyan",
}: {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: React.ComponentType<{ className?: string }>;
  accent?: "cyan" | "blue" | "emerald" | "amber" | "rose";
}) {
  const accentMap: Record<string, string> = {
    cyan: "text-cyan-400 bg-cyan-500/10 border-cyan-500/20",
    blue: "text-blue-400 bg-blue-500/10 border-blue-500/20",
    emerald: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
    amber: "text-amber-400 bg-amber-500/10 border-amber-500/20",
    rose: "text-rose-400 bg-rose-500/10 border-rose-500/20",
  };
  return (
    <div className="rounded-xl border border-slate-800/80 bg-[#0b1222] p-4 shadow-sm transition-colors hover:border-cyan-500/30">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            {title}
          </p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-100">
            {value}
          </p>
          {subtitle && (
            <p className="mt-1 text-xs text-slate-400">{subtitle}</p>
          )}
        </div>
        <div className={`rounded-lg border p-2.5 ${accentMap[accent]}`}>
          <Icon className="h-5 w-5" />
        </div>
      </div>
    </div>
  );
}

export function TaskStatusBadge({ status }: { status: TaskStatus }) {
  switch (status) {
    case "COMPLETED":
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300 border border-emerald-500/30">
          <CheckCircle2 className="h-3 w-3" /> COMPLETED
        </span>
      );
    case "RUNNING":
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-xs font-medium text-cyan-300 border border-cyan-500/30">
          <Loader2 className="h-3 w-3 animate-spin" /> RUNNING
        </span>
      );
    case "QUEUED":
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300 border border-amber-500/30">
          <Clock className="h-3 w-3" /> QUEUED
        </span>
      );
    case "FAILED":
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300 border border-rose-500/30">
          <AlertTriangle className="h-3 w-3" /> FAILED
        </span>
      );
    default:
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-700/40 px-2.5 py-0.5 text-xs font-medium text-slate-300 border border-slate-600/40">
          <XCircle className="h-3 w-3" /> {status}
        </span>
      );
  }
}

export function PriorityBadge({
  label,
  confidence,
}: {
  label: PriorityLabel | null;
  confidence?: number | null;
}) {
  if (!label) return <span className="text-xs text-slate-500">—</span>;
  const styles: Record<PriorityLabel, string> = {
    High: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    Medium: "bg-blue-500/15 text-blue-300 border-blue-500/30",
    Low: "bg-slate-700/40 text-slate-300 border-slate-600/40",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium ${styles[label]}`}
    >
      {label}
      {confidence != null && (
        <span className="opacity-75">({Math.round(confidence * 100)}%)</span>
      )}
    </span>
  );
}

export function LatencyBadge({
  sensitive,
  confidence,
}: {
  sensitive: number | null;
  confidence?: number | null;
}) {
  if (sensitive === null || sensitive === undefined) {
    return <span className="text-xs text-slate-500">—</span>;
  }
  if (sensitive === 1) {
    return (
      <span className="inline-flex items-center gap-1 rounded-md border border-cyan-500/30 bg-cyan-500/15 px-2 py-0.5 text-xs font-medium text-cyan-300">
        Sensitive {confidence != null ? `(${Math.round(confidence * 100)}%)` : ""}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800/60 px-2 py-0.5 text-xs font-medium text-slate-300">
      Non-sensitive
    </span>
  );
}

export function DeviceBadge({
  device,
  mode,
}: {
  device: DeviceType | null;
  mode?: ExecutionMode | null;
}) {
  if (!device) {
    return <span className="text-xs text-slate-500">Pending</span>;
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium ${
        device === "GPU"
          ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
          : "border-blue-500/30 bg-blue-500/15 text-blue-300"
      }`}
    >
      {device === "GPU" ? (
        <Zap className="h-3 w-3" />
      ) : (
        <Cpu className="h-3 w-3" />
      )}
      {device}
      {mode === "REAL_CUDA" && (
        <span className="ml-0.5 text-[10px] text-emerald-200">CUDA</span>
      )}
    </span>
  );
}
