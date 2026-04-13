"""
YARN Simulator — Yet Another Resource Negotiator (simulated)

YARN manages cluster resources: CPU cores and memory.
In our FL system, each client node is a YARN NodeManager,
and the server acts as the ResourceManager.

Concepts demonstrated:
  - NodeManager registration with resource capacity
  - Container allocation per job
  - Resource utilization tracking
"""

import time


class YARNSimulator:

    def __init__(self):
        self.nodes = {}         # {node_id: resource_info}
        self.active_jobs = {}   # {job_id: assignment_info}
        self.completed = []

    def register_node(self, node_id: str, num_samples: int):
        """Register a NodeManager with resource capacity based on dataset size."""
        vcores = max(2, min(8, num_samples // 10_000))
        memory_gb = max(2, min(16, num_samples // 5_000))

        self.nodes[node_id] = {
            "id": node_id,
            "vcores_total": vcores,
            "memory_gb_total": memory_gb,
            "vcores_used": 0,
            "memory_gb_used": 0,
            "status": "active",
            "registered_at": time.time(),
        }

    def assign_job(self, node_id: str, job_id: str):
        """Allocate a container for a job on the given node."""
        if node_id in self.nodes:
            n = self.nodes[node_id]
            n["vcores_used"] = min(n["vcores_total"], n["vcores_used"] + 2)
            n["memory_gb_used"] = min(n["memory_gb_total"], n["memory_gb_used"] + 1)

        self.active_jobs[job_id] = {
            "job_id": job_id,
            "node": node_id,
            "started_at": time.time(),
            "status": "running",
        }

    def release_job(self, node_id: str, job_id: str):
        """Release container resources after job completes."""
        if node_id in self.nodes:
            n = self.nodes[node_id]
            n["vcores_used"] = max(0, n["vcores_used"] - 2)
            n["memory_gb_used"] = max(0, n["memory_gb_used"] - 1)

        if job_id in self.active_jobs:
            job = self.active_jobs.pop(job_id)
            job["status"] = "completed"
            job["finished_at"] = time.time()
            self.completed.append(job)

    def get_active_jobs(self) -> list:
        return list(self.active_jobs.values())

    def get_status(self) -> dict:
        return {
            "nodes": list(self.nodes.values()),
            "total_vcores": sum(n["vcores_total"] for n in self.nodes.values()),
            "used_vcores": sum(n["vcores_used"] for n in self.nodes.values()),
            "total_memory_gb": sum(n["memory_gb_total"] for n in self.nodes.values()),
            "used_memory_gb": sum(n["memory_gb_used"] for n in self.nodes.values()),
            "active_jobs": len(self.active_jobs),
            "completed_jobs": len(self.completed),
        }
