"""Real hardware task execution engine for CPU and NVIDIA CUDA GPU via PyTorch/NumPy."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

import numpy as np

from app.core.schemas import DeviceType, ExecutionMode, TaskRecord, WorkloadType

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


class RealTaskExecutor:
    """Executes real tensor/matrix workloads on CPU or NVIDIA CUDA GPU and measures exact timings."""

    def __init__(self) -> None:
        self._cuda_lock = threading.Lock()

    @staticmethod
    def cuda_ready() -> bool:
        return bool(_HAS_TORCH and torch.cuda.is_available())

    def execute(self, task: TaskRecord, device: DeviceType) -> Dict[str, Any]:
        """Run workload on selected device and return measured H2D, compute, D2H, and total ms."""
        if device == DeviceType.GPU:
            if not self.cuda_ready():
                raise RuntimeError(
                    "Requested GPU execution, but torch.cuda.is_available() is False."
                )
            return self._execute_cuda(task)
        return self._execute_cpu(task)

    def _execute_cuda(self, task: TaskRecord) -> Dict[str, Any]:
        # Bound dimension so real execution stays interactive while remaining compute-measurable
        dim = min(max(task.input_size, 64), 4096)
        batch = min(max(task.batch_size, 1), 512)
        iters = min(max(task.iterations, 1), 25)

        device = torch.device("cuda:0")
        with self._cuda_lock:
            # Create host tensors before timing transfer + kernel + result copy
            if task.workload_type == WorkloadType.MATRIX_COMPUTE:
                host_a = torch.randn((dim, dim), dtype=torch.float32)
                host_b = torch.randn((dim, dim), dtype=torch.float32)
            elif task.workload_type == WorkloadType.AI_TRAINING:
                host_a = torch.randn((batch, dim), dtype=torch.float32)
                host_b = torch.randn((dim, dim), dtype=torch.float32)
            elif task.workload_type == WorkloadType.AI_INFERENCE:
                host_a = torch.randn((batch, dim), dtype=torch.float32)
                host_b = torch.randn((dim, dim), dtype=torch.float32)
            else:
                host_a = torch.randn((batch, dim), dtype=torch.float32)
                host_b = torch.randn((dim, max(64, dim // 2)), dtype=torch.float32)

            torch.cuda.synchronize(device)
            t_start = time.perf_counter()

            # Measure Host-to-Device transfer
            t_h2d_0 = time.perf_counter()
            dev_a = host_a.to(device)
            dev_b = host_b.to(device)
            torch.cuda.synchronize(device)
            h2d_ms = (time.perf_counter() - t_h2d_0) * 1000.0

            # Measure GPU kernel execution via CUDA Events
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()

            out = None
            if task.workload_type == WorkloadType.AI_TRAINING:
                w = dev_b.clone().detach().requires_grad_(True)
                target = torch.zeros((batch, dim), device=device, dtype=torch.float32)
                for _ in range(iters):
                    pred = torch.relu(dev_a @ w)
                    loss = torch.mean((pred - target) ** 2)
                    loss.backward()
                    with torch.no_grad():
                        w -= 0.01 * w.grad
                        w.grad.zero_()
                out = loss.detach()
            elif task.workload_type == WorkloadType.MATRIX_COMPUTE:
                acc = dev_a
                for _ in range(iters):
                    acc = torch.matmul(acc, dev_b)
                    acc = torch.tanh(acc)
                out = torch.mean(acc)
            elif task.workload_type == WorkloadType.AI_INFERENCE:
                x = dev_a
                for _ in range(iters):
                    x = torch.relu(torch.matmul(x, dev_b))
                out = torch.sum(x)
            else:
                x = torch.matmul(dev_a, dev_b)
                for _ in range(iters):
                    x = torch.sigmoid(x)
                out = torch.mean(x)

            ev_end.record()
            torch.cuda.synchronize(device)
            compute_ms = float(ev_start.elapsed_time(ev_end))

            # Measure Device-to-Host transfer
            t_d2h_0 = time.perf_counter()
            scalar_result = float(out.cpu().item())
            d2h_ms = (time.perf_counter() - t_d2h_0) * 1000.0

            total_ms = (time.perf_counter() - t_start) * 1000.0
            gpu_name = torch.cuda.get_device_name(0)
            mem_allocated_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)

            del dev_a, dev_b, out
            torch.cuda.empty_cache()

        return {
            "execution_mode": ExecutionMode.REAL_CUDA,
            "device_detail": gpu_name,
            "h2d_time_ms": round(h2d_ms, 3),
            "compute_time_ms": round(compute_ms, 3),
            "d2h_time_ms": round(d2h_ms, 3),
            "total_time_ms": round(total_ms, 3),
            "result_summary": {
                "cuda_verified": True,
                "cuda_device": gpu_name,
                "peak_torch_allocated_mb": mem_allocated_mb,
                "output_checksum": round(scalar_result, 6),
                "iterations_executed": iters,
            },
        }

    def _execute_cpu(self, task: TaskRecord) -> Dict[str, Any]:
        dim = min(max(task.input_size, 32), 2048)
        batch = min(max(task.batch_size, 1), 256)
        iters = min(max(task.iterations, 1), 15)

        t_start = time.perf_counter()

        if _HAS_TORCH:
            if task.workload_type == WorkloadType.MATRIX_COMPUTE:
                a = torch.randn((dim, dim), dtype=torch.float32)
                b = torch.randn((dim, dim), dtype=torch.float32)
                acc = a
                for _ in range(iters):
                    acc = torch.tanh(torch.matmul(acc, b))
                checksum = float(torch.mean(acc).item())
            elif task.workload_type == WorkloadType.AI_TRAINING:
                x = torch.randn((batch, dim), dtype=torch.float32)
                w = torch.randn((dim, dim), dtype=torch.float32, requires_grad=True)
                target = torch.zeros((batch, dim), dtype=torch.float32)
                loss_val = 0.0
                for _ in range(iters):
                    pred = torch.relu(x @ w)
                    loss = torch.mean((pred - target) ** 2)
                    loss.backward()
                    with torch.no_grad():
                        w -= 0.01 * w.grad
                        w.grad.zero_()
                    loss_val = float(loss.item())
                checksum = loss_val
            elif task.workload_type == WorkloadType.CPU_BOUND_CONTROL:
                # Sequential branching control-heavy workload on CPU
                arr = np.random.default_rng(42).normal(size=(batch * 256,))
                acc = 0.0
                for _ in range(iters):
                    for v in arr:
                        acc += v * 0.5 if v > 0 else -v * 0.25
                checksum = float(acc / max(len(arr), 1))
            else:
                x = torch.randn((batch, dim), dtype=torch.float32)
                w = torch.randn((dim, dim), dtype=torch.float32)
                for _ in range(iters):
                    x = torch.relu(torch.matmul(x, w))
                checksum = float(torch.mean(x).item())
        else:
            a = np.random.randn(batch, dim).astype(np.float32)
            b = np.random.randn(dim, dim).astype(np.float32)
            for _ in range(iters):
                a = np.maximum(0.0, a @ b)
            checksum = float(np.mean(a))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "execution_mode": ExecutionMode.REAL_CPU,
            "device_detail": "Host CPU",
            "h2d_time_ms": 0.0,
            "compute_time_ms": round(total_ms, 3),
            "d2h_time_ms": 0.0,
            "total_time_ms": round(total_ms, 3),
            "result_summary": {
                "cuda_verified": False,
                "output_checksum": round(checksum, 6),
                "iterations_executed": iters,
            },
        }
