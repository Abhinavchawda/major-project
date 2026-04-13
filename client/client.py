"""
Federated Learning Client — majorProject2

Connects to the FL server, trains locally on a CSV dataset,
and sends model weights back for FedAvg aggregation.

Usage:
    python client.py <dataset_path> [client_id]

Example:
    python client.py ../data/client1.csv client_1
"""

import requests
import numpy as np
import sys
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import time

SERVER_URL = "http://127.0.0.1:5000"


# ============================================================
# Utilities
# ============================================================

def post_progress(client_id: str, progress: int, status: str):
    """Report training progress to the server (non-blocking)."""
    try:
        requests.post(
            f"{SERVER_URL}/training-update",
            json={"client_id": client_id, "progress": progress, "status": status},
            timeout=3,
        )
    except Exception:
        pass  # progress updates are best-effort


def preprocess_data(file_path: str):
    """
    Load and preprocess a CSV dataset.
    Auto-detects the target column (Class / num / last column).
    Returns X_processed, y, preprocessing_info.
    """
    data = pd.read_csv(file_path)

    # Identify target column
    if "Class" in data.columns:
        target_col = "Class"
    elif "num" in data.columns:
        target_col = "num"
    else:
        target_col = data.columns[-1]

    # Keep only numeric feature columns
    feature_cols_all = [c for c in data.columns if c != target_col]
    X_raw = data[feature_cols_all].select_dtypes(include=[np.number])
    feature_cols = list(X_raw.columns)
    y = data[target_col].values

    # Fill missing values
    X_raw = X_raw.fillna(X_raw.mean())

    # Standardize
    scaler = StandardScaler()
    X_processed = scaler.fit_transform(X_raw)

    preprocessing_info = {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_cols": feature_cols,
        "target_col": target_col,
    }

    return X_processed, y, preprocessing_info


# ============================================================
# Main Training Flow
# ============================================================

def train(dataset_path: str, client_id: str = None):
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found: {dataset_path}")
        sys.exit(1)

    dataset_name = os.path.basename(dataset_path)
    if client_id is None:
        client_id = f"client_{os.getpid()}"

    print(f"[{client_id}] === Federated Learning Client ===")
    print(f"[{client_id}] Dataset : {dataset_name}")

    # ----------------------------------------------------------
    # 1. Load & preprocess data
    # ----------------------------------------------------------
    print(f"[{client_id}] Loading and preprocessing data...")
    X, y, preprocessing_info = preprocess_data(dataset_path)
    print(f"[{client_id}] {len(X)} samples | {X.shape[1]} features")

    # ----------------------------------------------------------
    # 2. Register with server (triggers HDFS block creation)
    # ----------------------------------------------------------
    try:
        resp = requests.post(
            f"{SERVER_URL}/register",
            json={
                "client_id": client_id,
                "dataset_info": {
                    "dataset": dataset_name,
                    "samples": len(X),
                    "features": X.shape[1],
                },
            },
            timeout=10,
        )
        reg_data = resp.json()
        print(f"[{client_id}] Registered — {reg_data.get('blocks_assigned', 0)} HDFS blocks allocated")
    except Exception as e:
        print(f"[{client_id}] Registration warning: {e}")

    post_progress(client_id, 10, "data_loaded")

    # ----------------------------------------------------------
    # 3. Train/test split
    # ----------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ----------------------------------------------------------
    # 4. Fetch global model
    # ----------------------------------------------------------
    print(f"[{client_id}] Fetching global model from server...")
    try:
        response = requests.get(f"{SERVER_URL}/get-model", timeout=10)
        weights = response.json().get("weights")
    except Exception:
        weights = None

    post_progress(client_id, 25, "training_started")

    # ----------------------------------------------------------
    # 5. Initialize local model
    # ----------------------------------------------------------
    model = SGDClassifier(loss="log_loss", random_state=42)

    # Dummy fit — ensures model knows about both classes
    dummy_idx = np.random.choice(len(X_train), size=min(100, len(X_train)), replace=False)
    X_dummy, y_dummy = X_train[dummy_idx], y_train[dummy_idx]

    if len(np.unique(y_dummy)) < 2:
        missing_class = 1 - np.unique(y_dummy)[0]
        missing_idx = np.where(y_train == missing_class)[0]
        if len(missing_idx) > 0:
            idx = np.random.choice(missing_idx)
            X_dummy = np.vstack([X_dummy, X_train[idx : idx + 1]])
            y_dummy = np.append(y_dummy, y_train[idx])

    model.fit(X_dummy, y_dummy)

    # Load existing global weights if dimensions match
    if weights is not None:
        coef = np.array(weights[0])
        intercept = np.array(weights[1])
        if coef.shape[1] == X_train.shape[1]:
            model.coef_ = coef
            model.intercept_ = intercept
            print(f"[{client_id}] Loaded global model weights for fine-tuning.")
        else:
            print(f"[{client_id}] Dimension mismatch — starting fresh.")

    # ----------------------------------------------------------
    # 6. Local training (Map phase in MapReduce terms)
    # ----------------------------------------------------------
    print(f"[{client_id}] Training locally... (MapReduce Map phase)")
    start_time = time.time()
    model.partial_fit(X_train, y_train)
    training_time = time.time() - start_time

    post_progress(client_id, 75, "evaluating")

    # ----------------------------------------------------------
    # 7. Evaluate
    # ----------------------------------------------------------
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"[{client_id}] Training complete in {training_time:.2f}s | Accuracy: {accuracy:.4f}")

    post_progress(client_id, 90, "sending_weights")

    # ----------------------------------------------------------
    # 8. Send weights to server (Reduce phase — FedAvg)
    # ----------------------------------------------------------
    updated_weights = [model.coef_.tolist(), model.intercept_.tolist()]

    try:
        resp = requests.post(
            f"{SERVER_URL}/send-weights",
            json={
                "client_id": client_id,
                "weights": updated_weights,
                "preprocessing": preprocessing_info,
                "metrics": {
                    "accuracy": float(accuracy),
                    "training_time": float(training_time),
                    "samples": int(len(X_train)),
                },
            },
            timeout=30,
        )
        result = resp.json()
        print(f"[{client_id}] Weights sent — Round {result.get('round', '?')} | Server accuracy: {result.get('accuracy')}")
    except Exception as e:
        print(f"[{client_id}] Failed to send weights: {e}")

    post_progress(client_id, 100, "idle")

    # ----------------------------------------------------------
    # Structured output (matches original format)
    # ----------------------------------------------------------
    print("-----------------------------------")
    print(f"Dataset:       {dataset_name}")
    print(f"Samples:       {len(X_train)}")
    print(f"Training Time: {training_time:.2f}s")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("-----------------------------------")

    return accuracy, training_time


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python client.py <dataset_path> [client_id]")
        sys.exit(1)

    path = sys.argv[1]
    cid = sys.argv[2] if len(sys.argv) > 2 else None
    train(path, cid)
