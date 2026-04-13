"""
MapReduce Simulator

Federated Learning maps naturally to MapReduce:
  Map phase   → Each client trains on its local data partition
  Reduce phase → Server aggregates (FedAvg) model weights from all clients

This module tracks Map/Reduce jobs for the dashboard.
"""

import uuid
import time


class MapReduceSimulator:

    def __init__(self):
        self.active_jobs = {}    # {job_id: job_info}
        self.job_history = []

    def start_map(self, node_id: str) -> str:
        job_id = f"job_{uuid.uuid4().hex[:6]}"
        self.active_jobs[job_id] = {
            "id": job_id,
            "type": "MAP",
            "node": node_id,
            "phase": "map",
            "status": "running",
            "description": f"Local training on {node_id}",
            "started_at": time.time(),
        }
        return job_id

    def start_shuffle(self, node_id: str) -> str:
        job_id = f"job_{uuid.uuid4().hex[:6]}"
        self.active_jobs[job_id] = {
            "id": job_id,
            "type": "SHUFFLE",
            "node": node_id,
            "phase": "shuffle",
            "status": "running",
            "description": f"Shuffle/sort weights from {node_id}",
            "started_at": time.time(),
        }
        return job_id

    def start_reduce(self, node_id: str, num_features: int) -> str:
        job_id = f"job_{uuid.uuid4().hex[:6]}"
        self.active_jobs[job_id] = {
            "id": job_id,
            "type": "REDUCE",
            "node": node_id,
            "phase": "reduce",
            "status": "running",
            "description": f"FedAvg aggregation ({num_features} features)",
            "started_at": time.time(),
        }
        return job_id

    def complete_job(self, job_id: str):
        if job_id in self.active_jobs:
            job = self.active_jobs.pop(job_id)
            job["status"] = "completed"
            job["finished_at"] = time.time()
            job["duration_s"] = round(job["finished_at"] - job["started_at"], 3)
            self.job_history.append(job)

    def get_status(self) -> dict:
        return {
            "active_jobs": list(self.active_jobs.values()),
            "completed_jobs": len(self.job_history),
            "recent_history": self.job_history[-5:],
        }
