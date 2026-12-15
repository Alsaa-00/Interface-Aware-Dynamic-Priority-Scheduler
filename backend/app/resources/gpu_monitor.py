"""NVIDIA GPU detection and real-time monitoring via NVML (pynvml) and PyTorch CUDA."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import pynvml  # type: ignore

    _HAS_PYNVML = True
except Exception:
    pynvml = None
    _HAS_PYNVML = False

try:
    import torch  # type: ignore

    _HAS_TORCH = True
    _TORCH_IMPORT_ERROR: Optional[str] = None
except Exception as exc:
    torch = None
    _HAS_TORCH = False
    _TORCH_IMPORT_ERROR = str(exc)


class GPUMonitor:
    """Detects and monitors NVIDIA GPU hardware without fabricating missing metrics."""

    def __init__(self) -> None:
        self._nvml_initialized = False
        self._nvml_error: Optional[str] = None
        self._init_nvml()

    def _init_nvml(self) -> None:
        if not _HAS_PYNVML:
            self._nvml_error = "pynvml library is not installed."
            return
        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self._nvml_error = None
        except Exception as exc:
            self._nvml_initialized = False
            self._nvml_error = str(exc)

    def _safe_nvml(self, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception:
            return None

    def get_torch_cuda_info(self) -> Dict[str, Any]:
        """Inspect PyTorch and CUDA runtime availability."""
        if not _HAS_TORCH:
            return {
                "torch_installed": False,
                "torch_version": None,
                "cuda_available": False,
                "cuda_version": None,
                "device_count": 0,
                "devices": [],
                "error": _TORCH_IMPORT_ERROR or "PyTorch is not installed.",
            }
        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
        devices: List[Dict[str, Any]] = []
        if cuda_available:
            for idx in range(device_count):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_mb": round(props.total_memory / (1024 * 1024), 2),
                        "compute_capability": f"{props.major}.{props.minor}",
                        "multi_processor_count": props.multi_processor_count,
                    }
                )
        return {
            "torch_installed": True,
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "device_count": device_count,
            "devices": devices,
            "error": None if cuda_available else "torch.cuda.is_available() returned False.",
        }

    def get_gpu_status(self) -> Dict[str, Any]:
        """Return complete real GPU hardware, driver, CUDA, and NVML telemetry."""
        torch_info = self.get_torch_cuda_info()

        if not self._nvml_initialized and _HAS_PYNVML:
            self._init_nvml()

        nvml_devices: List[Dict[str, Any]] = []
        driver_version: Optional[str] = None
        nvml_cuda_version: Optional[str] = None

        if self._nvml_initialized:
            raw_driver = self._safe_nvml(pynvml.nvmlSystemGetDriverVersion)
            if isinstance(raw_driver, bytes):
                driver_version = raw_driver.decode("utf-8", errors="ignore")
            elif raw_driver is not None:
                driver_version = str(raw_driver)

            raw_cuda = self._safe_nvml(pynvml.nvmlSystemGetCudaDriverVersion_v2)
            if isinstance(raw_cuda, int):
                major = raw_cuda // 1000
                minor = (raw_cuda % 1000) // 10
                nvml_cuda_version = f"{major}.{minor}"

            count = self._safe_nvml(pynvml.nvmlDeviceGetCount) or 0
            for idx in range(count):
                handle = self._safe_nvml(pynvml.nvmlDeviceGetHandleByIndex, idx)
                if handle is None:
                    continue
                name = self._safe_nvml(pynvml.nvmlDeviceGetName, handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="ignore")

                mem = self._safe_nvml(pynvml.nvmlDeviceGetMemoryInfo, handle)
                util = self._safe_nvml(pynvml.nvmlDeviceGetUtilizationRates, handle)
                temp = self._safe_nvml(
                    pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU
                )
                power_mw = self._safe_nvml(pynvml.nvmlDeviceGetPowerUsage, handle)
                power_limit_mw = self._safe_nvml(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)
                pcie_gen = self._safe_nvml(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, handle)
                pcie_width = self._safe_nvml(pynvml.nvmlDeviceGetCurrPcieLinkWidth, handle)

                # PCIe TX/RX throughput (only reported if NVML supports it on this driver)
                pcie_tx_kb_s = self._safe_nvml(
                    pynvml.nvmlDeviceGetPcieThroughput,
                    handle,
                    pynvml.NVML_PCIE_UTIL_TX_BYTES,
                )
                pcie_rx_kb_s = self._safe_nvml(
                    pynvml.nvmlDeviceGetPcieThroughput,
                    handle,
                    pynvml.NVML_PCIE_UTIL_RX_BYTES,
                )

                total_mb = round(mem.total / (1024 * 1024), 2) if mem else None
                used_mb = round(mem.used / (1024 * 1024), 2) if mem else None
                free_mb = round(mem.free / (1024 * 1024), 2) if mem else None

                nvml_devices.append(
                    {
                        "index": idx,
                        "name": name,
                        "total_memory_mb": total_mb,
                        "used_memory_mb": used_mb,
                        "free_memory_mb": free_mb,
                        "memory_utilization_pct": (
                            round((used_mb / total_mb) * 100.0, 2)
                            if total_mb and used_mb is not None
                            else None
                        ),
                        "gpu_utilization_pct": float(util.gpu) if util else None,
                        "memory_controller_utilization_pct": float(util.memory) if util else None,
                        "temperature_c": float(temp) if temp is not None else None,
                        "power_watts": round(power_mw / 1000.0, 2) if power_mw is not None else None,
                        "power_limit_watts": (
                            round(power_limit_mw / 1000.0, 2) if power_limit_mw is not None else None
                        ),
                        "pcie_link_gen": pcie_gen,
                        "pcie_link_width": pcie_width,
                        "pcie_tx_kb_s": pcie_tx_kb_s,
                        "pcie_rx_kb_s": pcie_rx_kb_s,
                    }
                )

        # Merge primary device summary without inventing values if absent
        primary_nvml = nvml_devices[0] if nvml_devices else None
        primary_torch = torch_info["devices"][0] if torch_info["devices"] else None

        gpu_detected = bool(nvml_devices or torch_info["devices"])
        cuda_available = bool(torch_info["cuda_available"])

        warning_message: Optional[str] = None
        if not gpu_detected:
            warning_message = (
                "No NVIDIA GPU detected via NVML or PyTorch CUDA. "
                "Live GPU execution is disabled; tasks will execute on CPU or in explicit simulation mode."
            )
        elif not cuda_available:
            warning_message = (
                "NVIDIA GPU hardware detected, but PyTorch CUDA execution is unavailable "
                f"({torch_info.get('error')}). Real CUDA tasks will fall back to CPU."
            )

        return {
            "gpu_detected": gpu_detected,
            "cuda_available": cuda_available,
            "nvml_available": self._nvml_initialized,
            "nvml_error": self._nvml_error,
            "driver_version": driver_version,
            "nvml_cuda_version": nvml_cuda_version,
            "torch_version": torch_info["torch_version"],
            "torch_cuda_version": torch_info["cuda_version"],
            "torch_error": torch_info["error"],
            "primary_gpu": {
                "name": (primary_nvml or {}).get("name") or (primary_torch or {}).get("name"),
                "compute_capability": (primary_torch or {}).get("compute_capability"),
                "multi_processor_count": (primary_torch or {}).get("multi_processor_count"),
                "total_memory_mb": (primary_nvml or {}).get("total_memory_mb")
                or (primary_torch or {}).get("total_memory_mb"),
                "used_memory_mb": (primary_nvml or {}).get("used_memory_mb"),
                "free_memory_mb": (primary_nvml or {}).get("free_memory_mb"),
                "memory_utilization_pct": (primary_nvml or {}).get("memory_utilization_pct"),
                "gpu_utilization_pct": (primary_nvml or {}).get("gpu_utilization_pct"),
                "temperature_c": (primary_nvml or {}).get("temperature_c"),
                "power_watts": (primary_nvml or {}).get("power_watts"),
                "power_limit_watts": (primary_nvml or {}).get("power_limit_watts"),
                "pcie_link_gen": (primary_nvml or {}).get("pcie_link_gen"),
                "pcie_link_width": (primary_nvml or {}).get("pcie_link_width"),
                "pcie_tx_kb_s": (primary_nvml or {}).get("pcie_tx_kb_s"),
                "pcie_rx_kb_s": (primary_nvml or {}).get("pcie_rx_kb_s"),
            }
            if gpu_detected
            else None,
            "devices": nvml_devices if nvml_devices else torch_info["devices"],
            "warning": warning_message,
        }
