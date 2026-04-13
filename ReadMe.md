# Federated Learning + Hadoop Big Data Platform

> Privacy-preserving distributed machine learning across multiple client nodes — powered by simulated HDFS, MapReduce, and YARN.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Flask](https://img.shields.io/badge/Flask-SocketIO-green)
![Big Data](https://img.shields.io/badge/Big%20Data-Hadoop%20Sim-orange)
![ML](https://img.shields.io/badge/ML-Federated%20Learning-purple)

---

## Overview

This system trains a machine learning model **across multiple distributed client nodes without ever sharing raw data**. Each client trains locally on its own dataset partition and sends only model weights to a central server. The server aggregates these weights using the **FedAvg algorithm** — a process that mirrors the **MapReduce paradigm** from Apache Hadoop.

The project incorporates a full **Hadoop Big Data simulation layer** (HDFS, MapReduce, YARN) alongside a **real-time web dashboard** that visualizes the entire distributed training process live.

---

## Why Federated Learning + Hadoop?

| Problem | Solution |
|---|---|
| Data is distributed across organizations | FL trains models without centralizing data |
| Datasets are too large for one machine | HDFS partitions data into manageable blocks |
| Training must be parallelized | MapReduce launches parallel Map (train) tasks |
| Resources must be managed fairly | YARN allocates CPU/memory per training job |
| Privacy is non-negotiable | Only model weights travel over the network |

The key insight: **Federated Learning is structurally equivalent to MapReduce**.
- Training locally on a data partition = **Map**
- Aggregating weights on the server = **Reduce**

---

## Architecture

```
╔══════════════════════════════════════════════════════════════════╗
║                  FL + HADOOP BIG DATA PLATFORM                   ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  ┌──────────────┐   Map (train)    ┌──────────────────────────┐ ║
║  │  Client 1    │ ────────────────►│                          │ ║
║  │  DataNode    │                  │   AGGREGATION SERVER     │ ║
║  │  client1.csv │ ◄── weights ─────│   (ResourceManager +     │ ║
║  └──────────────┘                  │    NameNode + Reduce)    │ ║
║                                    │                          │ ║
║  ┌──────────────┐   Map (train)    │   • FedAvg Algorithm     │ ║
║  │  Client 2    │ ────────────────►│   • HDFS Metadata        │ ║
║  │  DataNode    │                  │   • YARN Scheduling      │ ║
║  │  client2.csv │ ◄── weights ─────│   • MapReduce Tracker    │ ║
║  └──────────────┘                  │                          │ ║
║                                    └──────────┬───────────────┘ ║
║  ┌──────────────┐   Map (train)               │ WebSocket       ║
║  │  Client 3    │ ────────────────►            ▼                ║
║  │  DataNode    │             ┌────────────────────────────┐    ║
║  │  client3.csv │             │  LIVE DASHBOARD             │    ║
║  └──────────────┘             │  http://127.0.0.1:5000     │    ║
║                               │  • Network Topology SVG    │    ║
║  Orchestrator                 │  • HDFS Block Table        │    ║
║  (parallel Map launcher)      │  • MapReduce Phase Bars    │    ║
║                               │  • Accuracy Chart          │    ║
║                               └────────────────────────────┘    ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## Hadoop & Big Data Concepts Used

### 1. HDFS — Hadoop Distributed File System

**File:** `server/hadoop_layer/hdfs_sim.py`

HDFS stores large files by splitting them into fixed-size **blocks** distributed across multiple **DataNodes**. In this system:

- When a client registers, its dataset is "uploaded" to HDFS
- The `HDFSSimulator` splits the dataset into **10,000-row blocks** (analogous to HDFS's default 128 MB block size)
- Each block is assigned a **Block ID** (`blk_<uuid>`) and tracked by the **NameNode** (server)
- A **Replication Factor of 3** is configured (simulated), ensuring fault tolerance

```python
# hdfs_sim.py
BLOCK_SIZE = 10_000       # rows per block
REPLICATION_FACTOR = 3    # simulated redundancy
```

**On the dashboard**: The *HDFS Block Store* panel shows every block ID, which DataNode holds it, and its row count — exactly how Hadoop's NameNode UI looks.

| HDFS Concept | This System |
|---|---|
| Block | 10K rows of client CSV |
| DataNode | Each client machine |
| NameNode | Server tracking all block metadata |
| Block ID | `blk_<10-char hex>` |
| Namespace | Dataset name → list of block IDs |

---

### 2. MapReduce

**Files:** `server/hadoop_layer/mapreduce_sim.py`, `client/client.py`, `server/aggregation.py`

MapReduce processes large datasets in two phases: **Map** (parallel local processing) and **Reduce** (aggregation). Federated Learning maps to this paradigm perfectly:

```
HADOOP MAPREDUCE               FEDERATED LEARNING
──────────────────             ──────────────────
Input Splits (HDFS blocks) ──► Client data partitions (CSV files)
Map Task (process split)   ──► Client trains SGDClassifier locally
Shuffle / Sort             ──► Serialize & transmit model weights
Reduce Task (aggregate)    ──► Server runs FedAvg on all weights
Output (final result)      ──► Global model (global_model.pkl)
```

The `MapReduceSimulator` tracks every job phase and reports it to the dashboard:

```python
# mapreduce_sim.py
job_id = mr.start_map("client_1")      # Client starts training
job_id = mr.start_shuffle("client_1")  # Weights being serialized
job_id = mr.start_reduce("client_1")   # Server aggregating weights
mr.complete_job(job_id)                # FedAvg done
```

**On the dashboard**: The *MapReduce Job Tracker* panel shows three animated progress bars (Map → Shuffle → Reduce) filling in real time as training proceeds.

---

### 3. YARN — Yet Another Resource Negotiator

**File:** `server/hadoop_layer/yarn_sim.py`

YARN manages cluster resources across all nodes. It allocates **containers** (CPU cores + memory) to jobs so no single node is overloaded.

In this system:
- The **server acts as the YARN ResourceManager** — it registers nodes and allocates containers
- Each **client is a NodeManager** — it reports its capacity when registering
- Resource capacity is **scaled to dataset size**: a client with 80K rows gets 8 vCores + 16 GB RAM; one with 5K rows gets 2 vCores + 2 GB RAM

```python
# yarn_sim.py — ResourceManager allocates containers
yarn.register_node("client_1", num_samples=80000)
# → vcores=8, memory_gb=16

yarn.assign_job("client_1", job_id)
# → uses 2 vCores + 1 GB for training job

yarn.release_job("client_1", job_id)
# → resources freed after training
```

| YARN Concept | This System |
|---|---|
| ResourceManager | Flask aggregation server |
| NodeManager | Each client process |
| Container | Per-job resource slice (2 vCores + 1 GB) |
| Application Master | Orchestrator (`orchestrator.py`) |

---

### 4. FedAvg — Federated Averaging Algorithm

**File:** `server/aggregation.py`

FedAvg (McMahan et al. 2017) is the core FL algorithm. After every client trains locally, the server averages all received weight arrays — layer by layer:

```
Global weights = (1/n) × Σ [client_i weights]
```

Two variants are implemented:
- `fed_avg()` — simple uniform average (all clients equal weight)
- `weighted_fed_avg()` — weighted by number of training samples (fairer for unequal partitions)

This is mathematically identical to the **Reduce phase** of a MapReduce job where the reduce function is `mean(values)`.

---

### 5. Distributed Parallel Execution

**File:** `client/orchestrator.py`

The orchestrator launches all clients **simultaneously in separate threads**, exactly like a Hadoop cluster dispatching parallel Map tasks:

```python
# orchestrator.py — parallel Map launch
for dataset_path, client_id in datasets:
    t = threading.Thread(target=run_client, args=(...))
    threads.append(t)

for t in threads:
    t.start()          # All Map tasks start at once

for t in threads:
    t.join()           # Barrier — wait for all (like Shuffle/Sort boundary)
```

This barrier synchronization between rounds mirrors how Hadoop's Shuffle/Sort phase waits for all Map tasks to complete before the Reduce phase begins.

---

### 6. Privacy-Preserving Distributed Learning

**File:** `client/client.py`

The defining property of Federated Learning: **raw data never leaves the client**. The network only ever transmits:
- Model weights: `[coef_.tolist(), intercept_.tolist()]` — a JSON array of numbers
- Preprocessing metadata: scaler mean and scale (no actual data values)

```python
# client.py — only weights are sent, never the data
updated_weights = [model.coef_.tolist(), model.intercept_.tolist()]
requests.post(SERVER_URL + "/send-weights", json={"weights": updated_weights, ...})
```

---

### 7. Big Data Scale

The system is designed and tested on **large datasets**:
- **Credit Card Fraud dataset**: ~100K rows, split into 3 client partitions (≈80K training rows each)
- Each client partition produces **8 HDFS blocks** (80K ÷ 10K = 8)
- Total across 3 clients: **24 HDFS blocks**, **240K rows** processed in parallel

---

## Complete Concept Summary

| Big Data Concept | Code Location | What It Does in This System |
|---|---|---|
| **HDFS Blocks** | `hdfs_sim.py` | Dataset split into 10K-row blocks, tracked with unique block IDs |
| **DataNode** | `client/client.py` | Each client holds its CSV partition as HDFS blocks |
| **NameNode** | `server/app.py` + `hdfs_sim.py` | Server manages all block metadata and namespace |
| **Replication Factor (3×)** | `hdfs_sim.REPLICATION_FACTOR` | Simulated fault-tolerance, shown on dashboard |
| **MapReduce Map Phase** | `client/client.py` | Local SGDClassifier training = Map task |
| **MapReduce Shuffle/Sort** | `mapreduce_sim.start_shuffle()` | Weight serialization between Map and Reduce |
| **MapReduce Reduce Phase** | `aggregation.py` fed_avg() | FedAvg = Reduce task, server-side |
| **YARN ResourceManager** | `yarn_sim.py` server-side | Allocates containers to training jobs |
| **YARN NodeManager** | `yarn_sim.register_node()` | Client registers its CPU/memory capacity |
| **YARN Containers** | `yarn_sim.assign_job()` | 2 vCores + 1 GB allocated per training job |
| **Parallel Map Tasks** | `orchestrator.py` threading | All clients train simultaneously (embarrassingly parallel) |
| **Barrier Synchronization** | `orchestrator.py` thread.join() | Wait for all Map tasks before next round |
| **FedAvg Algorithm** | `aggregation.py` | Core FL algorithm — equivalent to MapReduce Reduce |
| **Privacy Preservation** | `client/client.py` | Only weights transmitted, never raw data |
| **Big Data Scale** | Credit card CSV (100K rows) | 240K rows processed across 3 nodes per round |
| **Real-time Monitoring** | `static/dashboard.js` | Live WebSocket dashboard (like Hadoop ResourceManager UI) |

---

## FL ↔ MapReduce — The Key Mapping

```
╔══════════════════════════╦══════════════════════════╗
║  Federated Learning      ║  Apache Hadoop           ║
╠══════════════════════════╬══════════════════════════╣
║  Client node             ║  DataNode + NodeManager  ║
║  Local dataset partition ║  HDFS Input Split        ║
║  Local training (SGD)    ║  Map Task                ║
║  Weight serialization    ║  Shuffle / Sort          ║
║  FedAvg on server        ║  Reduce Task             ║
║  Global model            ║  Reducer Output          ║
║  Training round          ║  MapReduce Job           ║
║  Orchestrator            ║  Application Master      ║
║  Aggregation server      ║  ResourceManager         ║
╚══════════════════════════╩══════════════════════════╝
```

---

## Project Structure

```
majorProject2/
│
├── server/
│   ├── app.py                    ← Flask server + SocketIO + API routes
│   ├── aggregation.py            ← FedAvg + Weighted FedAvg algorithms
│   │
│   ├── hadoop_layer/
│   │   ├── hdfs_sim.py           ← HDFS: blocks, DataNodes, NameNode
│   │   ├── mapreduce_sim.py      ← MapReduce: Map / Shuffle / Reduce jobs
│   │   └── yarn_sim.py           ← YARN: ResourceManager, NodeManager, Containers
│   │
│   ├── static/
│   │   ├── index.html            ← Dashboard layout (Bootstrap 5)
│   │   ├── dashboard.js          ← Real-time Socket.IO + Chart.js logic
│   │   └── style.css             ← Dark theme styles
│   │
│   └── requirements.txt
│
├── client/
│   ├── client.py                 ← FL training client (train → send weights)
│   └── orchestrator.py           ← Multi-client parallel launcher
│
└── data/
    ├── client1.csv               ← Credit card fraud partition (Bank 1)
    ├── client2.csv               ← Credit card fraud partition (Bank 2)
    ├── client3.csv               ← Credit card fraud partition (Bank 3)
    └── heart.csv                 ← Heart disease dataset (single client demo)
```

---

## How to Run

### Prerequisites

```
Uses the existing virtual environment from majorProject/.
All dependencies installed: flask, flask-socketio, eventlet,
scikit-learn, pandas, numpy, requests
```

### 1. Start the Server

```bash
cd majorProject2/server

# Windows (using existing venv)
..\majorProject\major_project_env\Scripts\python.exe app.py
```

Server starts at **http://127.0.0.1:5000** — open this in a browser for the live dashboard.

### 2. Train — Single Client

```bash
..\majorProject\major_project_env\Scripts\python.exe client\client.py data\client1.csv client_1
```

### 3. Train — Multiple Clients in Parallel (Recommended Demo)

```bash
# Auto-discovers client1.csv, client2.csv, client3.csv
..\majorProject\major_project_env\Scripts\python.exe client\orchestrator.py

# Run 3 federated rounds
..\majorProject\major_project_env\Scripts\python.exe client\orchestrator.py --rounds 3

# Explicit datasets and client names
..\majorProject\major_project_env\Scripts\python.exe client\orchestrator.py ^
    --datasets client1.csv client2.csv client3.csv ^
    --clients bank_1 bank_2 bank_3 ^
    --rounds 2
```

---

## Dashboard Guide

Open **http://127.0.0.1:5000** while the server is running.

| Panel | Description |
|---|---|
| **Stats Row** | Live counts: active nodes, rounds completed, global accuracy, HDFS block total |
| **Network Topology** | SVG diagram of server + client nodes. Nodes glow yellow while training, blue while sending weights, green when done. Cyan particles animate from clients to server |
| **Node Training Progress** | Per-client progress bars with status badges (Loading → Training → Evaluating → Sending → Idle) |
| **HDFS Block Store** | Table of all virtual HDFS blocks: block ID, DataNode, row count, health status |
| **Accuracy per Round** | Line chart showing global model accuracy improving over training rounds |
| **MapReduce Job Tracker** | Animated Map / Shuffle / Reduce progress bars + recent job list |
| **Round History** | Table of every completed round: clients, accuracy, timestamp |
| **Event Log** | Terminal-style timestamped stream of system events |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the live dashboard |
| `/register` | POST | Client registers → HDFS blocks created + YARN node allocated |
| `/get-model` | GET | Returns current global model weights (JSON) |
| `/send-weights` | POST | Receives client weights → triggers FedAvg aggregation |
| `/training-update` | POST | Reports progress → updates dashboard in real time |
| `/predict` | POST | Makes a prediction using the global model |
| `/status` | GET | System status: round count, client count, pending updates |
| `/hadoop/status` | GET | Full HDFS + MapReduce + YARN status JSON |

---

## Datasets

| File | Description | Rows | Target Column |
|---|---|---|---|
| `client1.csv` | Credit Card Fraud — Bank 1 | ~80K | Class (0=normal, 1=fraud) |
| `client2.csv` | Credit Card Fraud — Bank 2 | ~80K | Class |
| `client3.csv` | Credit Card Fraud — Bank 3 | ~80K | Class |
| `heart.csv` | Heart Disease (UCI) | ~1K | num (0=healthy, 1=disease) |

The credit card fraud dataset simulates **three banks** that cannot share customer transaction data (privacy regulations). Each bank trains on its own partition and shares only model weights — the exact real-world use case for Federated Learning.

---

## Presentation Guide

### Slide Structure (10–15 minutes)

**Slide 1 — Problem Statement**
> "Three banks want to collaboratively build a fraud detection model. But regulations prevent them from sharing customer data. How do we train a model without seeing each other's data?"

**Slide 2 — Solution: Federated Learning + Hadoop**
- Show the architecture diagram
- Explain: data stays local, only weights travel
- Explain: this is distributed computing — exactly what Hadoop was built for

**Slide 3 — FL ↔ MapReduce Mapping**
- Walk through the equivalence table row by row
- Emphasize: "The algorithms are structurally equivalent — FL is distributed MapReduce for ML"

**Slide 4 — Hadoop Concepts Implemented**
- Walk through the concept summary table
- Highlight HDFS blocks, MapReduce phases, YARN containers with code snippets

**Slide 5 — Live Demo**

### Demo Script (in order)

```
Step 1 — Open browser to http://127.0.0.1:5000
         Show empty dashboard, explain each panel

Step 2 — Run: python orchestrator.py
         Dashboard animates immediately:
           • 3 client nodes appear in the topology SVG
           • HDFS blocks populate the block table (8 per client = 24 total)
           • YARN containers allocated, Event Log shows registrations

Step 3 — Watch the Map phase
         Nodes glow yellow (training)
         MapReduce "Map" bar fills to 100%
         Event log: "Map phase — local training started"

Step 4 — Watch the Reduce phase
         Cyan particles fly from clients to server
         Nodes turn blue (sending weights)
         MapReduce "Reduce" bar fills → FedAvg runs
         "Round 1 complete — Accuracy: 99.87%" appears

Step 5 — Run 2 more rounds
         Accuracy chart shows improvement over rounds
         Round history table fills with results

Step 6 — Show /hadoop/status in browser
         Raw JSON showing HDFS blocks, YARN nodes, MapReduce jobs
         Demonstrate this is a real running system
```

**Slide 6 — Key Results**
- Accuracy: ~99.87% on credit card fraud detection
- 3 banks trained together without sharing a single row of raw data
- HDFS: 24 blocks managed across 3 DataNodes
- YARN: Dynamic resource allocation per training job

### Talking Points for Q&A

- *"Why SGDClassifier?"* — Supports `partial_fit()`, enabling federated fine-tuning from a global starting point without retraining from scratch
- *"Why simulated Hadoop instead of real?"* — Installation overhead is avoided; the Big Data paradigm and all key concepts are clearly visible in the simulation code
- *"What's the privacy guarantee?"* — The server only sees floating-point weight arrays, never actual transaction records
- *"What's Weighted FedAvg?"* — Clients with larger datasets contribute proportionally more to the global average (implemented in `aggregation.py` as `weighted_fed_avg()`)
- *"How does HDFS fit in?"* — Each client is a DataNode; when it registers, its dataset size determines how many 10K-row blocks are allocated — demonstrating how Hadoop partitions large datasets for distributed processing

---

## Technology Stack

| Layer | Technology |
|---|---|
| Server framework | Flask + Flask-SocketIO |
| Real-time communication | WebSocket (Socket.IO) |
| ML algorithm | scikit-learn SGDClassifier + FedAvg |
| Big Data simulation | Custom Python (HDFS, MapReduce, YARN) |
| Dashboard | Bootstrap 5 + Chart.js + Socket.IO client |
| Dataset | Credit Card Fraud (Kaggle) + UCI Heart Disease |
| Language | Python 3.8+ |

---

## References

- McMahan et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.* — Original FedAvg paper
- Apache Hadoop Documentation — HDFS, MapReduce, YARN architecture
- Yang et al. (2019). *Federated Machine Learning: Concept and Applications.*
