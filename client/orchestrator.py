"""
Federated Learning Orchestrator — majorProject2

Launches multiple client processes in parallel to simulate
distributed training across nodes, similar to how a Hadoop
cluster launches parallel Map tasks.

Usage:
    # Auto-discover client*.csv in data/ directory:
    python orchestrator.py

    # Specify datasets explicitly:
    python orchestrator.py --datasets client1.csv client2.csv client3.csv

    # Run multiple rounds:
    python orchestrator.py --rounds 3

    # Custom data directory:
    python orchestrator.py --data-dir /path/to/data --rounds 2
"""

import subprocess
import threading
import sys
import os
import time
import argparse
import glob

PYTHON = sys.executable
CLIENT_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "client.py")


def run_client(dataset_path: str, client_id: str, results: dict):
    """Launch a single client as a subprocess and collect its output."""
    print(f"  [Orchestrator] Launching {client_id}  →  {os.path.basename(dataset_path)}")

    start = time.time()
    proc = subprocess.run(
        [PYTHON, CLIENT_SCRIPT, dataset_path, client_id],
        capture_output=True,
        text=True,
    )
    duration = time.time() - start

    results[client_id] = {
        "dataset": os.path.basename(dataset_path),
        "exit_code": proc.returncode,
        "duration": duration,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }

    status = "OK" if proc.returncode == 0 else "FAILED"
    print(f"  [Orchestrator] {client_id} finished in {duration:.1f}s  [{status}]")

    # Echo client output indented
    for line in proc.stdout.strip().split("\n"):
        if line.strip():
            print(f"    {line}")

    if proc.returncode != 0 and proc.stderr.strip():
        print(f"    [STDERR] {proc.stderr.strip()[:300]}")


def run_federation(datasets: list, rounds: int = 1):
    """
    Run federated learning for N rounds across given (dataset, client_id) pairs.
    Each round launches all clients in parallel (simulating distributed execution).
    """
    separator = "=" * 62
    print(f"\n{separator}")
    print(f"  Federated Learning Orchestrator  |  Hadoop Big Data Sim")
    print(f"  Clients : {len(datasets)}   |   Rounds : {rounds}")
    print(f"{separator}\n")

    for round_num in range(1, rounds + 1):
        print(f"{'─' * 62}")
        print(f"  Round {round_num}/{rounds}  —  Launching {len(datasets)} parallel Map tasks")
        print(f"{'─' * 62}")

        threads = []
        results = {}

        for dataset_path, client_id in datasets:
            t = threading.Thread(
                target=run_client, args=(dataset_path, client_id, results)
            )
            threads.append(t)

        # Start all clients simultaneously (parallel Map phase)
        for t in threads:
            t.start()
            time.sleep(0.15)   # tiny stagger to avoid file-lock race on first run

        # Wait for all to finish (barrier sync — like shuffle/sort boundary)
        for t in threads:
            t.join()

        # Round summary
        print(f"\n  Round {round_num} Summary (Reduce / FedAvg done on server)")
        for cid, r in results.items():
            icon = "✓" if r["exit_code"] == 0 else "✗"
            print(f"    {icon}  {cid:<14}  {r['dataset']:<20}  {r['duration']:.1f}s")

        if round_num < rounds:
            print()

    print(f"\n{separator}")
    print(f"  Federation complete!  {rounds} round(s) × {len(datasets)} nodes")
    print(f"  Dashboard: http://127.0.0.1:5000")
    print(f"{separator}\n")


def discover_datasets(data_dir: str) -> list:
    """Auto-discover CSV files in data_dir, preferring client*.csv naming."""
    client_csvs = sorted(glob.glob(os.path.join(data_dir, "client*.csv")))
    if client_csvs:
        return [(f, f"client_{i + 1}") for i, f in enumerate(client_csvs)]

    all_csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    return [(f, f"client_{i + 1}") for i, f in enumerate(all_csvs)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="FL Orchestrator — runs multiple clients in parallel"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        help="CSV file names (relative to --data-dir) or absolute paths"
    )
    parser.add_argument(
        "--clients", nargs="+",
        help="Client IDs matching --datasets (optional)"
    )
    parser.add_argument(
        "--rounds", type=int, default=1,
        help="Number of federated learning rounds (default: 1)"
    )
    parser.add_argument(
        "--data-dir", default=os.path.join(os.path.dirname(__file__), "..", "data"),
        help="Directory containing CSV datasets"
    )
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)

    if args.datasets:
        datasets = []
        for i, d in enumerate(args.datasets):
            path = d if os.path.isabs(d) else os.path.join(data_dir, d)
            cid = args.clients[i] if args.clients and i < len(args.clients) else f"client_{i + 1}"
            datasets.append((path, cid))
    else:
        datasets = discover_datasets(data_dir)

    if not datasets:
        print(f"[Orchestrator] No datasets found in '{data_dir}'.")
        print("  Put client1.csv, client2.csv, ... in the data/ folder,")
        print("  or use --datasets flag.")
        sys.exit(1)

    print(f"[Orchestrator] Found {len(datasets)} dataset(s) in {data_dir}")
    for path, cid in datasets:
        print(f"  {cid} → {os.path.basename(path)}")

    run_federation(datasets, rounds=args.rounds)
