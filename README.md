# IADPS — Interface-Aware and Priority-Aware Dynamic Scheduling Framework

A self-contained, local academic research prototype for dynamic workload scheduling across heterogeneous **CPU** and **NVIDIA GPU** resources.

> **100% Standalone & Local**: IADPS runs completely locally on your laptop or workstation. It has **no dependency** on Antigravity, external cloud services, or remote APIs. All ML models, SQLite storage, hardware monitoring, CUDA execution, and the React dashboard run directly on your machine.

---

## 1. System & Installation Requirements

### Supported Operating Systems
- **Linux** (Ubuntu 22.04 / 24.04 recommended)
- **Windows 10 / 11** (native PowerShell, or **WSL2 Ubuntu** if Windows Application Control blocks CUDA DLLs)
- **macOS** (Apple Silicon / Intel — runs in **CPU-only mode** since NVIDIA CUDA is unavailable on macOS)

### Core Software Prerequisites
- **Python**: `3.10` or `3.11` / `3.12` (tested on Python `3.11.18`) with `pip` and `venv`
- **Node.js & npm**: Node.js `18+` or `20+` / `22+` LTS (tested on Node `v22.14.0` and npm `10.9.2`)

### NVIDIA CUDA & GPU Driver Requirements (Optional — for GPU Execution)
- **GPU**: CUDA-capable NVIDIA GPU (Compute Capability `>= 6.0` recommended)
- **NVIDIA Driver**:
  - Windows / WSL2: Recent Game Ready / Studio / RTX Enterprise driver (`535+`; tested with `582.16` supporting CUDA `13.0`)
  - Linux: `nvidia-driver-535+` (verify with `nvidia-smi`)
- **PyTorch CUDA Build**: Installed from PyTorch's CUDA wheel index matching your driver's supported CUDA runtime (e.g., `cu124`, `cu126`, `cu128`, or `cu130`). You do **not** need the full system CUDA Toolkit (`nvcc`) installed separately because PyTorch wheels bundle the CUDA runtime libraries (`libcudart`, `cuBLAS`, `cuDNN`).

---

## 2. Exact Dependencies

### Backend Python Packages (`backend/requirements.txt`)
- `fastapi>=0.115.0` (tested `0.168.1`)
- `uvicorn[standard]>=0.32.0` (tested `0.57.0`)
- `pydantic>=2.9.0` (tested `2.14.4`)
- `numpy>=1.26.0` (tested `2.4.6`)
- `pandas>=2.2.0` (tested `3.1.2`)
- `scikit-learn>=1.5.0` (tested `1.9.1`)
- `joblib>=1.4.0` (tested `1.6.0`)
- `psutil>=6.0.0` (tested `7.2.2`)
- `nvidia-ml-py>=12.560.0` (provides `pynvml`, tested `13.620.70`)
- `websockets>=13.0` (tested `17.4`)
- `pytest>=8.3.0` (tested `9.2.0`)
- `httpx>=0.27.0` (tested `0.29.0`)
- `torch>=2.5.0` (tested `2.14.1+cu130`)

### Frontend Node.js Packages (`frontend/package.json`)
- **Runtime**: `react` (`^18.3.1`), `react-dom` (`^18.3.1`), `axios` (`^1.7.9`), `recharts` (`^2.15.0`), `lucide-react` (`^0.468.0`)
- **Dev/Build**: `vite` (`^6.0.5`), `typescript` (`^5.7.2`), `tailwindcss` (`^3.4.17`), `postcss` (`^8.4.49`), `autoprefixer` (`^10.4.20`), `@vitejs/plugin-react` (`^4.3.4`), `@types/react` (`^18.3.0`), `@types/react-dom` (`^18.3.0`)

---

## 3. Environment Variables & Configuration Files

No secrets or API keys are needed. All configuration files are included:

- `backend/requirements.txt` — Python dependencies
- `backend/.env.example` — Optional backend env vars:
  - `IADPS_DB_PATH`: Custom SQLite path (defaults to `backend/iadps.db`)
- `frontend/package.json` & `frontend/package-lock.json` — Exact npm dependency graph
- `frontend/vite.config.ts` — Proxies `/api/*` and `/ws/*` to `http://127.0.0.1:8000`
- `frontend/tailwind.config.js`, `frontend/postcss.config.js`, `frontend/tsconfig.json`
- `frontend/.env.example` — Optional frontend env vars:
  - `VITE_API_BASE`: Leave unset during `npm run dev` (uses Vite proxy). Set to `http://127.0.0.1:8000` only if hosting the static `dist/` build separately.

---

## 4. Installation & Startup Guide

Extract the ZIP archive, then open two terminals (one for Backend, one for Frontend).

### Option A: With NVIDIA GPU + CUDA

#### 1) Backend Setup (Linux / macOS / WSL2)
```bash
cd iadps/backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Install PyTorch with CUDA (adjust cu124 / cu126 / cu130 to match `nvidia-smi`)
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

#### 1) Backend Setup (Windows PowerShell)
```powershell
cd iadps\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

#### 2) Retrain ML Models on Your Laptop Hardware (Recommended)
Pre-trained Random Forest models (`backend/models/*.joblib`) are included for immediate startup, **but** they were calibrated on the original machine. To calibrate predictions to **your laptop's CPU/GPU**:
```bash
# Inside activated backend .venv
python -m app.ml.benchmark_collector
python -m app.ml.trainer
```

#### 3) Start the Backend Server
```bash
# Inside activated backend .venv (from iadps/backend)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- API Health Check: `http://127.0.0.1:8000/api/health`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

#### 4) Frontend Setup & Start (Terminal 2)
```bash
cd iadps/frontend
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```
Open **`http://localhost:5173`** in your browser.

---

### Option B: CPU-Only Mode (No NVIDIA GPU Available)

IADPS automatically detects when CUDA / NVML is unavailable, displays an explicit warning on the **NVIDIA GPU Monitoring** page (never fabricating telemetry), and routes all real workloads to host CPU (`REAL_CPU`) while still supporting **SIMULATED** CPU+GPU comparison experiments on the **Performance Comparison** page.

1. Install the lightweight CPU-only PyTorch build before `requirements.txt`:
   - **Linux / macOS / WSL2**:
     ```bash
     cd iadps/backend
     python3 -m venv .venv
     source .venv/bin/activate
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install -r requirements.txt
     ```
   - **Windows PowerShell**:
     ```powershell
     cd iadps\backend
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install -r requirements.txt
     ```
2. Optional: Re-collect CPU-only training measurements on your laptop:
   ```bash
   python -m app.ml.trainer
   ```
   *(If no CUDA GPU is present, `cpu_time_regressor`, `priority_agent`, and `latency_sensitivity_agent` train on CPU measurements and `gpu_time_regressor` cleanly reports `unavailable_no_gpu_measurements`.)*
3. Start backend (`uvicorn app.main:app --host 0.0.0.0 --port 8000`) and frontend (`npm run dev -- --host 0.0.0.0 --port 5173`) normally.

---

## 5. Running Verification Tests

```bash
cd iadps/backend
# Activate .venv first, then:
pytest -v tests/test_iadps.py
```

---

## 6. Troubleshooting

| Issue | Cause & Fix |
| :--- | :--- |
| **`WinError 4551` loading `c10_cuda.dll` on Windows** | Windows Application Control / Smart App Control is blocking unsigned/downloaded CUDA DLLs. Either switch to CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) or run the project inside **WSL2 Ubuntu** (where NVIDIA GPU passthrough works natively). |
| **`torch.cuda.is_available()` is `False` even with an NVIDIA GPU** | Driver version is older than the PyTorch CUDA wheel, or CPU-only PyTorch was installed. Run `nvidia-smi` to check max supported CUDA version, then reinstall PyTorch with the matching `--index-url` (e.g. `cu124`, `cu126`, or `cu130`). |
| **`pynvml` / NVML warning on startup** | Normal on machines without an NVIDIA GPU or inside containers/macOS. The framework gracefully degrades to CPU execution and clearly displays the GPU warning banner in the UI. |
| **Frontend shows "Unable to reach IADPS backend API"** | Ensure the FastAPI backend is running on port `8000` (`http://127.0.0.1:8000/api/health`). If running on a different port, update `frontend/vite.config.ts` or set `VITE_API_BASE`. |
| **Port `8000` or `5173` already in use** | Run backend on another port (`uvicorn app.main:app --port 8001`) and update `frontend/vite.config.ts` proxy target accordingly, or pass `--port 5174` to Vite. |
| **SQLite database reset** | Stop the backend and delete `backend/iadps.db`, `backend/iadps.db-wal`, and `backend/iadps.db-shm`. A fresh schema is created automatically on next startup. |
