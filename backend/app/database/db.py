"""SQLite persistence layer for IADPS tasks, experiments, and configuration."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import DB_PATH
from app.core.schemas import TaskRecord


class DatabaseManager:
    """Thread-safe SQLite storage manager using WAL mode."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    workload_type TEXT NOT NULL,
                    service_class TEXT NOT NULL,
                    selected_device TEXT,
                    execution_mode TEXT,
                    arrival_time REAL NOT NULL,
                    completion_time REAL,
                    dynamic_priority_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_status_arrival
                ON tasks (status, arrival_time DESC);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    workload_size INTEGER NOT NULL,
                    hardware_config_json TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    notes TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduler_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    config_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def upsert_task(self, task: TaskRecord) -> None:
        payload = task.model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, status, workload_type, service_class,
                    selected_device, execution_mode, arrival_time,
                    completion_time, dynamic_priority_score, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status=excluded.status,
                    selected_device=excluded.selected_device,
                    execution_mode=excluded.execution_mode,
                    completion_time=excluded.completion_time,
                    dynamic_priority_score=excluded.dynamic_priority_score,
                    payload_json=excluded.payload_json;
                """,
                (
                    task.task_id,
                    task.status.value,
                    task.workload_type.value,
                    task.service_class.value,
                    task.selected_device.value if task.selected_device else None,
                    task.execution_mode.value if task.execution_mode else None,
                    task.arrival_time,
                    task.completion_time,
                    task.dynamic_priority_score,
                    payload,
                ),
            )
            conn.commit()

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if not row:
            return None
        return TaskRecord.model_validate_json(row["payload_json"])

    def list_tasks(
        self, status: Optional[str] = None, limit: int = 200
    ) -> List[TaskRecord]:
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT payload_json FROM tasks WHERE status = ? ORDER BY arrival_time DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload_json FROM tasks ORDER BY arrival_time DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [TaskRecord.model_validate_json(r["payload_json"]) for r in rows]

    def save_experiment(self, record: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, created_at, mode, seed, workload_size,
                    hardware_config_json, model_version, results_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    results_json=excluded.results_json,
                    notes=excluded.notes;
                """,
                (
                    record["experiment_id"],
                    record["created_at"],
                    record["mode"],
                    int(record["seed"]),
                    int(record["workload_size"]),
                    json.dumps(record["hardware_config"]),
                    record["model_version"],
                    json.dumps(record["results"]),
                    record.get("notes"),
                ),
            )
            conn.commit()

    def list_experiments(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "experiment_id": r["experiment_id"],
                    "created_at": r["created_at"],
                    "mode": r["mode"],
                    "seed": r["seed"],
                    "workload_size": r["workload_size"],
                    "hardware_config": json.loads(r["hardware_config_json"]),
                    "model_version": r["model_version"],
                    "results": json.loads(r["results_json"]),
                    "notes": r["notes"],
                }
            )
        return out

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)
            ).fetchone()
        if not r:
            return None
        return {
            "experiment_id": r["experiment_id"],
            "created_at": r["created_at"],
            "mode": r["mode"],
            "seed": r["seed"],
            "workload_size": r["workload_size"],
            "hardware_config": json.loads(r["hardware_config_json"]),
            "model_version": r["model_version"],
            "results": json.loads(r["results_json"]),
            "notes": r["notes"],
        }

    def save_scheduler_config(self, config_dict: Dict[str, Any], updated_at: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scheduler_config (id, config_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    config_json=excluded.config_json,
                    updated_at=excluded.updated_at;
                """,
                (json.dumps(config_dict), updated_at),
            )
            conn.commit()

    def load_scheduler_config(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT config_json FROM scheduler_config WHERE id = 1"
            ).fetchone()
        if not row:
            return None
        return json.loads(row["config_json"])
