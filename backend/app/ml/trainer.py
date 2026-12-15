"""Random Forest training pipeline for execution-time regressors and priority/latency agents."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import MODELS_DIR, ensure_directories
from app.ml.benchmark_collector import DATASET_PATH, collect_measured_dataset
from app.ml.features import FEATURE_COLUMNS, FEATURE_DISPLAY_NAMES

METADATA_PATH = MODELS_DIR / "model_metadata.json"
CPU_REGRESSOR_PATH = MODELS_DIR / "cpu_time_rf.joblib"
GPU_REGRESSOR_PATH = MODELS_DIR / "gpu_time_rf.joblib"
PRIORITY_CLF_PATH = MODELS_DIR / "priority_agent_rf.joblib"
LATENCY_CLF_PATH = MODELS_DIR / "latency_agent_rf.joblib"


def _feature_importance_list(rf_model: Any) -> List[Dict[str, Any]]:
    importances = rf_model.feature_importances_
    items = [
        {
            "feature": col,
            "label": FEATURE_DISPLAY_NAMES.get(col, col),
            "importance": round(float(val), 5),
        }
        for col, val in zip(FEATURE_COLUMNS, importances)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def _split_train_val_test(
    df: pd.DataFrame,
    seed: int = 42,
    stratify_col: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict 70/15/15 split before fitting scalers/models to prevent data leakage."""
    strat = df[stratify_col] if stratify_col and df[stratify_col].nunique() > 1 else None
    try:
        train_df, temp_df = train_test_split(
            df, test_size=0.30, random_state=seed, stratify=strat
        )
    except ValueError:
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed)

    strat_temp = (
        temp_df[stratify_col]
        if stratify_col and temp_df[stratify_col].nunique() > 1
        else None
    )
    try:
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=seed, stratify=strat_temp
        )
    except ValueError:
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed)

    return train_df, val_df, test_df


def train_all_models(
    dataset_path: Path = DATASET_PATH,
    seed: int = 42,
    auto_collect_if_missing: bool = False,
) -> Dict[str, Any]:
    """Train CPU/GPU regressors and Priority/Latency Random Forest classifiers on measured data."""
    ensure_directories()

    if not dataset_path.exists():
        if auto_collect_if_missing:
            collect_measured_dataset(samples=120, seed=seed, output_path=dataset_path)
        else:
            raise FileNotFoundError(
                f"Measured dataset not found at {dataset_path}. Run benchmark_collector first."
            )

    df = pd.read_csv(dataset_path)
    if len(df) < 15:
        raise ValueError(f"Need at least 15 measured samples to train models; got {len(df)}.")

    # 1. CPU Time Random Forest Regressor
    cpu_df = df.dropna(subset=["actual_cpu_time_ms"]).copy()
    cpu_train, cpu_val, cpu_test = _split_train_val_test(cpu_df, seed=seed)

    cpu_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=160,
                    max_depth=12,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    cpu_pipe.fit(cpu_train[FEATURE_COLUMNS], cpu_train["actual_cpu_time_ms"])
    cpu_pred_test = cpu_pipe.predict(cpu_test[FEATURE_COLUMNS])
    cpu_pred_val = cpu_pipe.predict(cpu_val[FEATURE_COLUMNS])

    cpu_metrics = {
        "train_samples": len(cpu_train),
        "val_samples": len(cpu_val),
        "test_samples": len(cpu_test),
        "val_mae_ms": round(float(mean_absolute_error(cpu_val["actual_cpu_time_ms"], cpu_pred_val)), 4),
        "mae_ms": round(float(mean_absolute_error(cpu_test["actual_cpu_time_ms"], cpu_pred_test)), 4),
        "rmse_ms": round(float(math.sqrt(mean_squared_error(cpu_test["actual_cpu_time_ms"], cpu_pred_test))), 4),
        "r2_score": round(float(r2_score(cpu_test["actual_cpu_time_ms"], cpu_pred_test)), 4),
        "feature_importances": _feature_importance_list(cpu_pipe.named_steps["rf"]),
    }
    joblib.dump(cpu_pipe, CPU_REGRESSOR_PATH)

    # 2. GPU Time Random Forest Regressor (only if measured GPU data exists)
    gpu_df = df.dropna(subset=["actual_gpu_time_ms"]).copy()
    gpu_metrics: Optional[Dict[str, Any]] = None
    if len(gpu_df) >= 12:
        gpu_train, gpu_val, gpu_test = _split_train_val_test(gpu_df, seed=seed)
        gpu_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=12,
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        gpu_pipe.fit(gpu_train[FEATURE_COLUMNS], gpu_train["actual_gpu_time_ms"])
        gpu_pred_test = gpu_pipe.predict(gpu_test[FEATURE_COLUMNS])
        gpu_pred_val = gpu_pipe.predict(gpu_val[FEATURE_COLUMNS])
        gpu_metrics = {
            "train_samples": len(gpu_train),
            "val_samples": len(gpu_val),
            "test_samples": len(gpu_test),
            "val_mae_ms": round(float(mean_absolute_error(gpu_val["actual_gpu_time_ms"], gpu_pred_val)), 4),
            "mae_ms": round(float(mean_absolute_error(gpu_test["actual_gpu_time_ms"], gpu_pred_test)), 4),
            "rmse_ms": round(float(math.sqrt(mean_squared_error(gpu_test["actual_gpu_time_ms"], gpu_pred_test))), 4),
            "r2_score": round(float(r2_score(gpu_test["actual_gpu_time_ms"], gpu_pred_test)), 4),
            "feature_importances": _feature_importance_list(gpu_pipe.named_steps["rf"]),
        }
        joblib.dump(gpu_pipe, GPU_REGRESSOR_PATH)
    elif GPU_REGRESSOR_PATH.exists():
        GPU_REGRESSOR_PATH.unlink()

    # 3. Agent 1: Priority Classifier (High, Medium, Low)
    prio_df = df.dropna(subset=["priority_class"]).copy()
    p_train, p_val, p_test = _split_train_val_test(
        prio_df, seed=seed, stratify_col="priority_class"
    )
    prio_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    prio_pipe.fit(p_train[FEATURE_COLUMNS], p_train["priority_class"])
    p_pred_test = prio_pipe.predict(p_test[FEATURE_COLUMNS])
    p_pred_val = prio_pipe.predict(p_val[FEATURE_COLUMNS])
    prio_labels = sorted(list(prio_pipe.classes_))
    priority_metrics = {
        "classes": prio_labels,
        "train_samples": len(p_train),
        "val_samples": len(p_val),
        "test_samples": len(p_test),
        "val_accuracy": round(float(accuracy_score(p_val["priority_class"], p_pred_val)), 4),
        "accuracy": round(float(accuracy_score(p_test["priority_class"], p_pred_test)), 4),
        "precision_weighted": round(
            float(precision_score(p_test["priority_class"], p_pred_test, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(p_test["priority_class"], p_pred_test, average="weighted", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(p_test["priority_class"], p_pred_test, average="weighted", zero_division=0)),
            4,
        ),
        "confusion_matrix": confusion_matrix(
            p_test["priority_class"], p_pred_test, labels=prio_labels
        ).tolist(),
        "feature_importances": _feature_importance_list(prio_pipe.named_steps["rf"]),
    }
    joblib.dump(prio_pipe, PRIORITY_CLF_PATH)

    # 4. Agent 2: Latency Sensitivity Classifier (1 = Sensitive, 0 = Non-sensitive)
    lat_df = df.dropna(subset=["latency_sensitive"]).copy()
    l_train, l_val, l_test = _split_train_val_test(
        lat_df, seed=seed, stratify_col="latency_sensitive"
    )
    lat_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    lat_pipe.fit(l_train[FEATURE_COLUMNS], l_train["latency_sensitive"].astype(int))
    l_pred_test = lat_pipe.predict(l_test[FEATURE_COLUMNS])
    l_pred_val = lat_pipe.predict(l_val[FEATURE_COLUMNS])
    roc_auc = None
    if len(np.unique(l_test["latency_sensitive"])) > 1 and len(lat_pipe.classes_) > 1:
        pos_idx = list(lat_pipe.classes_).index(1)
        l_prob_test = lat_pipe.predict_proba(l_test[FEATURE_COLUMNS])[:, pos_idx]
        roc_auc = round(float(roc_auc_score(l_test["latency_sensitive"], l_prob_test)), 4)

    latency_metrics = {
        "train_samples": len(l_train),
        "val_samples": len(l_val),
        "test_samples": len(l_test),
        "val_accuracy": round(float(accuracy_score(l_val["latency_sensitive"], l_pred_val)), 4),
        "accuracy": round(float(accuracy_score(l_test["latency_sensitive"], l_pred_test)), 4),
        "precision": round(
            float(precision_score(l_test["latency_sensitive"], l_pred_test, zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(l_test["latency_sensitive"], l_pred_test, zero_division=0)),
            4,
        ),
        "f1_score": round(
            float(f1_score(l_test["latency_sensitive"], l_pred_test, zero_division=0)),
            4,
        ),
        "roc_auc": roc_auc,
        "feature_importances": _feature_importance_list(lat_pipe.named_steps["rf"]),
    }
    joblib.dump(lat_pipe, LATENCY_CLF_PATH)

    metadata = {
        "model_version": f"rf-iadps-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_status": "TRAINED_ON_MEASURED_DATA",
        "dataset_path": str(dataset_path),
        "total_samples": int(len(df)),
        "gpu_measured_samples": int(len(gpu_df)),
        "seed": seed,
        "leakage_prevention": "Stratified 70/15/15 train/val/test split performed prior to fitting StandardScaler & RandomForest estimators.",
        "models": {
            "cpu_time_regressor": {
                "algorithm": "RandomForestRegressor",
                "status": "trained",
                "metrics": cpu_metrics,
            },
            "gpu_time_regressor": {
                "algorithm": "RandomForestRegressor",
                "status": "trained" if gpu_metrics else "unavailable_no_gpu_measurements",
                "metrics": gpu_metrics,
            },
            "priority_agent": {
                "algorithm": "RandomForestClassifier",
                "status": "trained",
                "metrics": priority_metrics,
            },
            "latency_sensitivity_agent": {
                "algorithm": "RandomForestClassifier",
                "status": "trained",
                "metrics": latency_metrics,
            },
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = train_all_models(auto_collect_if_missing=True)
    print(json.dumps(meta, indent=2))
