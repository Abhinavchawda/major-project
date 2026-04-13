from flask import Flask, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit
import numpy as np
from aggregation import fed_avg
from hadoop_layer.hdfs_sim import HDFSSimulator
from hadoop_layer.mapreduce_sim import MapReduceSimulator
from hadoop_layer.yarn_sim import YARNSimulator
import pickle
import os
import time

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['SECRET_KEY'] = 'fl_hadoop_secret_2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# --- Global State ---
global_weights = None
preprocessing_info = None
client_updates = []
client_registry = {}   # {client_id: {status, dataset, rounds_participated, last_accuracy, progress}}
round_count = 0
round_history = []     # [{round, accuracy, clients, timestamp}]

# --- Hadoop Simulators ---
hdfs = HDFSSimulator()
mapreduce = MapReduceSimulator()
yarn = YARNSimulator()

MODEL_FILE = "global_model.pkl"
PREPROCESSING_FILE = "preprocessing.pkl"


def load_model():
    global global_weights, preprocessing_info
    try:
        with open(MODEL_FILE, 'rb') as f:
            global_weights = pickle.load(f)
        with open(PREPROCESSING_FILE, 'rb') as f:
            preprocessing_info = pickle.load(f)
        print("[Server] Loaded existing model from disk.")
    except FileNotFoundError:
        pass


def save_model():
    if global_weights is not None:
        with open(MODEL_FILE, 'wb') as f:
            pickle.dump(global_weights, f)
    if preprocessing_info is not None:
        with open(PREPROCESSING_FILE, 'wb') as f:
            pickle.dump(preprocessing_info, f)


def emit_system_state():
    state = {
        "round": round_count,
        "clients": client_registry,
        "hdfs_blocks": hdfs.get_block_summary(),
        "yarn_jobs": yarn.get_active_jobs(),
        "round_history": round_history[-15:],
        "global_accuracy": round_history[-1]["accuracy"] if round_history else None,
    }
    socketio.emit("system_state", state)


# ===========================
# ROUTES
# ===========================

@app.route("/")
def dashboard():
    return send_from_directory('static', 'index.html')


@app.route("/register", methods=["POST"])
def register_client():
    data = request.json
    client_id = data.get("client_id", f"client_{len(client_registry) + 1}")
    dataset_info = data.get("dataset_info", {})

    client_registry[client_id] = {
        "status": "registered",
        "dataset": dataset_info,
        "last_update": time.time(),
        "rounds_participated": 0,
        "last_accuracy": None,
        "progress": 0,
    }

    # Simulate HDFS upload
    blocks = hdfs.upload_dataset(
        client_id,
        dataset_info.get("samples", 0),
        dataset_info.get("dataset", "unknown"),
    )

    # Register with YARN
    yarn.register_node(client_id, dataset_info.get("samples", 0))

    socketio.emit("client_registered", {"client_id": client_id, "hdfs_blocks": len(blocks)})
    emit_system_state()

    print(f"[Server] Registered {client_id} — {len(blocks)} HDFS blocks created.")
    return jsonify({"message": f"Client {client_id} registered", "blocks_assigned": len(blocks)})


@app.route("/get-model", methods=["GET"])
def get_model():
    if global_weights is None:
        return jsonify({"weights": None})
    return jsonify({"weights": [w.tolist() for w in global_weights]})


@app.route("/send-weights", methods=["POST"])
def receive_weights():
    global global_weights, preprocessing_info, client_updates, round_count, round_history

    data = request.json
    client_id = data.get("client_id", "unknown")
    weights = [np.array(w) for w in data["weights"]]
    new_preprocessing = data.get("preprocessing")
    metrics = data.get("metrics", {})

    # Update registry
    if client_id in client_registry:
        client_registry[client_id]["status"] = "sending_weights"
        client_registry[client_id]["last_accuracy"] = metrics.get("accuracy")
        client_registry[client_id]["last_update"] = time.time()
        client_registry[client_id]["rounds_participated"] += 1

    # Simulate MapReduce Reduce phase
    num_features = weights[0].shape[1] if weights[0].ndim > 1 else len(weights[0])
    job_id = mapreduce.start_reduce(client_id, num_features)
    yarn.assign_job(client_id, job_id)
    socketio.emit("mapreduce_event", {"phase": "reduce", "client_id": client_id, "job_id": job_id})
    emit_system_state()

    # First client initialises model
    if global_weights is None:
        global_weights = weights
        if new_preprocessing:
            preprocessing_info = new_preprocessing
        if client_id in client_registry:
            client_registry[client_id]["status"] = "idle"
            client_registry[client_id]["progress"] = 100
        mapreduce.complete_job(job_id)
        yarn.release_job(client_id, job_id)
        save_model()
        emit_system_state()
        return jsonify({"message": "Model initialized", "round": round_count})

    client_updates.append({"weights": weights, "client_id": client_id, "metrics": metrics})

    # Aggregate immediately (single-client flow); in multi-client you'd wait for all
    all_weights = [u["weights"] for u in client_updates]
    global_weights = fed_avg(global_weights, all_weights)

    # Compute average accuracy for the round
    accs = [u["metrics"].get("accuracy") for u in client_updates if u["metrics"].get("accuracy") is not None]
    avg_accuracy = float(np.mean(accs)) if accs else None

    round_count += 1
    round_history.append({
        "round": round_count,
        "accuracy": avg_accuracy,
        "clients": [u["client_id"] for u in client_updates],
        "timestamp": time.time(),
    })
    client_updates = []

    if new_preprocessing:
        preprocessing_info = new_preprocessing

    if client_id in client_registry:
        client_registry[client_id]["status"] = "idle"
        client_registry[client_id]["progress"] = 100

    mapreduce.complete_job(job_id)
    yarn.release_job(client_id, job_id)
    save_model()

    socketio.emit("round_complete", {"round": round_count, "accuracy": avg_accuracy})
    emit_system_state()

    print(f"[Server] Round {round_count} complete. Accuracy: {avg_accuracy}")
    return jsonify({"message": "Weights aggregated", "round": round_count, "accuracy": avg_accuracy})


@app.route("/training-update", methods=["POST"])
def training_update():
    data = request.json
    client_id = data.get("client_id", "unknown")
    progress = data.get("progress", 0)
    status = data.get("status", "training")

    if client_id in client_registry:
        client_registry[client_id]["status"] = status
        client_registry[client_id]["progress"] = progress
        client_registry[client_id]["last_update"] = time.time()

    # Simulate MapReduce Map phase when training starts
    if status == "training_started":
        job_id = mapreduce.start_map(client_id)
        yarn.assign_job(client_id, job_id)
        socketio.emit("mapreduce_event", {"phase": "map", "client_id": client_id, "job_id": job_id})

    socketio.emit("training_progress", {"client_id": client_id, "progress": progress, "status": status})
    return jsonify({"ok": True})


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "round": round_count,
        "clients": len(client_registry),
        "hdfs_blocks": hdfs.get_block_count(),
        "yarn_active_jobs": len(yarn.get_active_jobs()),
        "pending_updates": len(client_updates),
    })


@app.route("/hadoop/status", methods=["GET"])
def hadoop_status():
    return jsonify({
        "hdfs": hdfs.get_full_status(),
        "mapreduce": mapreduce.get_status(),
        "yarn": yarn.get_status(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler

    if global_weights is None or preprocessing_info is None:
        return jsonify({"error": "Model not trained yet. Train a model first."})

    data = request.json
    raw_features = data.get("features", [])

    try:
        features_array = np.array(raw_features, dtype=float).reshape(1, -1)
        expected = len(preprocessing_info.get("feature_cols", []))
        if expected and features_array.shape[1] != expected:
            return jsonify({"error": f"Expected {expected} features, got {features_array.shape[1]}"})

        scaler = StandardScaler()
        scaler.mean_ = np.array(preprocessing_info["scaler_mean"])
        scaler.scale_ = np.array(preprocessing_info["scaler_scale"])
        X_processed = scaler.transform(features_array)

        model = SGDClassifier(loss="log_loss")
        model.fit(np.zeros((2, X_processed.shape[1])), [0, 1])
        model.coef_ = np.array(global_weights[0]).reshape(1, -1)
        model.intercept_ = np.array(global_weights[1])

        prediction = model.predict(X_processed)[0]
        proba = model.predict_proba(X_processed)[0]

        return jsonify({
            "prediction": int(prediction),
            "probability": proba.tolist(),
            "confidence": float(max(proba)),
        })
    except Exception as e:
        return jsonify({"error": str(e)})


# ===========================
# SOCKET EVENTS
# ===========================

@socketio.on("connect")
def handle_connect():
    emit("system_state", {
        "round": round_count,
        "clients": client_registry,
        "hdfs_blocks": hdfs.get_block_summary(),
        "yarn_jobs": yarn.get_active_jobs(),
        "round_history": round_history[-15:],
        "global_accuracy": round_history[-1]["accuracy"] if round_history else None,
    })


if __name__ == "__main__":
    load_model()
    print("[Server] Starting FL + Hadoop server on http://127.0.0.1:5000")
    socketio.run(app, debug=True, allow_unsafe_werkzeug=True)
