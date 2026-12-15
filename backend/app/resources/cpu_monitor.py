"""CPU and host memory monitoring using psutil."""

from __future__ import annotations

import os
import platform
from typing import Any, Dict, List

import psutil


class CPUMonitor:
    """Monitors host CPU utilization, cores, frequency, and system RAM."""

    def __init__(self) -> None:
        # Prime cpu_percent so subsequent non-blocking calls return meaningful deltas
        psutil.cpu_percent(interval=None)

    def get_cpu_status(self) -> Dict[str, Any]:
        cpu_pct = float(psutil.cpu_percent(interval=None))
        per_core: List[float] = [float(x) for x in psutil.cpu_percent(interval=None, percpu=True)]
        vm = psutil.virtual_memory()
        freq = psutil.cpu_freq()
        load_avg = None
        if hasattr(os, "getloadavg"):
            try:
                load_avg = [round(x, 2) for x in os.getloadavg()]
            except OSError:
                load_avg = None

        return {
            "platform": platform.system(),
            "platform_release": platform.release(),
            "architecture": platform.machine(),
            "physical_cores": psutil.cpu_count(logical=False) or 1,
            "logical_cores": psutil.cpu_count(logical=True) or 1,
            "cpu_utilization_pct": round(cpu_pct, 2),
            "per_core_utilization_pct": per_core,
            "cpu_freq_mhz": round(freq.current, 1) if freq else None,
            "load_average": load_avg,
            "ram_total_mb": round(vm.total / (1024 * 1024), 2),
            "ram_available_mb": round(vm.available / (1024 * 1024), 2),
            "ram_used_mb": round(vm.used / (1024 * 1024), 2),
            "ram_utilization_pct": round(float(vm.percent), 2),
        }
