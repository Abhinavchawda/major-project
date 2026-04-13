"""
HDFS Simulator — Hadoop Distributed File System (simulated)

Concepts demonstrated:
- File split into fixed-size blocks (default 10,000 rows)
- Each block assigned to a DataNode (client node)
- Replication factor tracked (default 3)
- NameNode metadata management
"""

import uuid
import time
import math


class HDFSSimulator:
    BLOCK_SIZE = 10_000       # rows per block
    REPLICATION_FACTOR = 3

    def __init__(self):
        self.blocks = {}        # {block_id: block_info}
        self.datanodes = {}     # {node_id: [block_ids]}
        self.namespaces = {}    # {dataset_name: [block_ids]}
        self.total_records = 0

    def upload_dataset(self, node_id: str, num_samples: int, dataset_name: str) -> list:
        """
        Simulate uploading a dataset to HDFS.
        Splits it into blocks and records them in the NameNode.
        Returns list of created block IDs.
        """
        if node_id not in self.datanodes:
            self.datanodes[node_id] = []

        num_blocks = max(1, math.ceil(num_samples / self.BLOCK_SIZE))
        created_blocks = []

        for i in range(num_blocks):
            block_id = f"blk_{uuid.uuid4().hex[:10]}"
            start_row = i * self.BLOCK_SIZE
            end_row = min((i + 1) * self.BLOCK_SIZE, num_samples)

            self.blocks[block_id] = {
                "id": block_id,
                "dataset": dataset_name,
                "datanode": node_id,
                "block_index": i,
                "start_row": start_row,
                "end_row": end_row,
                "size_rows": end_row - start_row,
                "replicas": [node_id],   # simplified single-replica
                "replication_factor": self.REPLICATION_FACTOR,
                "status": "healthy",
                "created_at": time.time(),
            }

            self.datanodes[node_id].append(block_id)
            created_blocks.append(block_id)

        self.total_records += num_samples
        if dataset_name not in self.namespaces:
            self.namespaces[dataset_name] = []
        self.namespaces[dataset_name].extend(created_blocks)

        return created_blocks

    def get_block_summary(self) -> list:
        return [
            {
                "id": b["id"],
                "dataset": b["dataset"],
                "datanode": b["datanode"],
                "size_rows": b["size_rows"],
                "status": b["status"],
            }
            for b in self.blocks.values()
        ]

    def get_block_count(self) -> int:
        return len(self.blocks)

    def get_full_status(self) -> dict:
        return {
            "total_blocks": len(self.blocks),
            "total_datanodes": len(self.datanodes),
            "total_records": self.total_records,
            "block_size": self.BLOCK_SIZE,
            "replication_factor": self.REPLICATION_FACTOR,
            "namespaces": {name: len(ids) for name, ids in self.namespaces.items()},
            "datanodes": {node: len(blocks) for node, blocks in self.datanodes.items()},
        }
