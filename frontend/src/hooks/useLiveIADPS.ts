import { useCallback, useEffect, useRef, useState } from "react";
import { iadpsApi } from "../services/api";
import type {
  ExperimentRecord,
  GPUStatusResponse,
  MLStatusResponse,
  SchedulerStatus,
  TaskRecord,
  TelemetryPoint,
} from "../types/iadps";

export function useLiveIADPS() {
  const [schedulerStatus, setSchedulerStatus] = useState<SchedulerStatus | null>(null);
  const [gpuStatus, setGpuStatus] = useState<GPUStatusResponse | null>(null);
  const [tasks, setTasks] = useState<TaskRecord[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetryPoint[]>([]);
  const [mlStatus, setMlStatus] = useState<MLStatusResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [sched, gpu, taskList, telem, ml, exps] = await Promise.all([
        iadpsApi.getSchedulerStatus(),
        iadpsApi.getGpuStatus(),
        iadpsApi.listTasks(200),
        iadpsApi.getTelemetryHistory(60),
        iadpsApi.getMlStatus(),
        iadpsApi.listExperiments(),
      ]);
      setSchedulerStatus(sched);
      setGpuStatus(gpu);
      setTasks(taskList);
      setTelemetry(telem);
      setMlStatus(ml);
      setExperiments(exps);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error ? err.message : "Unable to reach IADPS backend API."
      );
    }
  }, []);

  const refreshTasksAndStatus = useCallback(async () => {
    try {
      const [sched, taskList, telem, gpu] = await Promise.all([
        iadpsApi.getSchedulerStatus(),
        iadpsApi.listTasks(200),
        iadpsApi.getTelemetryHistory(60),
        iadpsApi.getGpuStatus(),
      ]);
      setSchedulerStatus(sched);
      setTasks(taskList);
      setTelemetry(telem);
      setGpuStatus(gpu);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error ? err.message : "Unable to reach IADPS backend API."
      );
    }
  }, []);

  useEffect(() => {
    refreshAll();
    const timer = setInterval(refreshTasksAndStatus, 2000);
    return () => clearInterval(timer);
  }, [refreshAll, refreshTasksAndStatus]);

  useEffect(() => {
    const apiBase = import.meta.env.VITE_API_BASE as string | undefined;
    let wsUrl: string;
    if (apiBase && apiBase.startsWith("http")) {
      wsUrl = `${apiBase.replace(/^http/, "ws").replace(/\/+$/, "")}/ws/live`;
    } else {
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      wsUrl = `${protocol}://${window.location.host}/ws/live`;
    }

    let alive = true;
    const connect = () => {
      try {
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;
        ws.onopen = () => {
          if (alive) setWsConnected(true);
        };
        ws.onmessage = (evt) => {
          if (!alive) return;
          try {
            const msg = JSON.parse(evt.data);
            if (msg.status) setSchedulerStatus(msg.status);
            if (msg.telemetry) setTelemetry(msg.telemetry);
            if (msg.type === "state_update") {
              iadpsApi.listTasks(200).then(setTasks).catch(() => {});
            }
          } catch {
            // ignore malformed frame
          }
        };
        ws.onclose = () => {
          if (alive) setWsConnected(false);
        };
        ws.onerror = () => {
          if (alive) setWsConnected(false);
        };
      } catch {
        setWsConnected(false);
      }
    };

    connect();
    return () => {
      alive = false;
      wsRef.current?.close();
    };
  }, []);

  return {
    schedulerStatus,
    gpuStatus,
    tasks,
    telemetry,
    mlStatus,
    experiments,
    wsConnected,
    backendError,
    refreshAll,
    refreshTasksAndStatus,
  };
}
