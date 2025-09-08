import asyncio
import httpx
import time
import json
import csv
import numpy as np
from pathlib import Path
from typing import List
from tqdm import tqdm
import argparse
import random

def now_stamp():
    return time.strftime("%Y%m%d_%H%M%S")

def default_payloads(n: int) -> List[dict]:
    seeds = [
        "This model is tiny but mighty.",
        "Benchmarking latency and throughput for API inference.",
        "Natural language processing is fun.",
        "Tiny BERT classification test sample.",
        "Another example sentence for stress testing.",
    ]
    return [{"text": random.choice(seeds)} for _ in range(n)]

async def worker(client: httpx.AsyncClient, url: str, payloads: List[dict], latencies_ms: List[float]):
    for payload in payloads:
        t0 = time.perf_counter()
        resp = await client.post(url, json=payload, timeout=30.0)
        _ = resp.json()  # force read
        lat = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat)

async def run_benchmark(
    total_requests: int,
    concurrency: int,
    server_url: str,
    batch: int = 1,
    out_dir: str = "sea/bench",
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    predict_url = f"{server_url.rstrip('/')}/predict"

    # Pre-build request payloads (optionally batched)
    if batch == 1:
        payloads = default_payloads(total_requests)
    else:
        # build batched payloads; total_requests interpreted as total *batches*
        single_batch = ["Sentence {}".format(i) for i in range(batch)]
        payloads = [{"texts": single_batch} for _ in range(total_requests)]

    latencies_ms: List[float] = []
    started = time.perf_counter()

    async with httpx.AsyncClient() as client:
        # Chunk payloads among workers
        chunks = [payloads[i::concurrency] for i in range(concurrency)]
        tasks = [asyncio.create_task(worker(client, predict_url, ch, latencies_ms)) for ch in chunks]

        # Simple progress bar
        with tqdm(total=total_requests, desc="Requests", unit="req") as pbar:
            prev = 0
            while any(not t.done() for t in tasks):
                done = sum(len(c[:0]) for c in chunks)  # dummy to satisfy linter
                # we can't easily get tick counts from workers; approximate by len(latencies_ms)
                current = len(latencies_ms)
                pbar.update(max(0, current - prev))
                prev = current
                await asyncio.sleep(0.1)

        await asyncio.gather(*tasks)

    duration_s = time.perf_counter() - started
    # Note: If batch>1, latency is per-batch; you can derive per-item by dividing.

    arr = np.array(latencies_ms, dtype=np.float64)
    stats = {
        "requests": total_requests,
        "concurrency": concurrency,
        "batch_size": batch,
        "server_url": server_url,
        "duration_s": duration_s,
        "throughput_req_per_s": total_requests / duration_s if duration_s > 0 else None,
        "latency_ms": {
            "mean": float(np.mean(arr)) if arr.size else None,
            "std": float(np.std(arr)) if arr.size else None,
            "p50": float(np.percentile(arr, 50)) if arr.size else None,
            "p90": float(np.percentile(arr, 90)) if arr.size else None,
            "p95": float(np.percentile(arr, 95)) if arr.size else None,
            "p99": float(np.percentile(arr, 99)) if arr.size else None,
            "min": float(np.min(arr)) if arr.size else None,
            "max": float(np.max(arr)) if arr.size else None,
        },
    }

    stamp = now_stamp()
    json_path = Path(out_dir) / f"results_{stamp}.json"
    csv_path  = Path(out_dir) / f"results_{stamp}.csv"

    with open(json_path, "w") as f:
        json.dump({"stats": stats, "latencies_ms": latencies_ms}, f, indent=2)

    # flat CSV of individual latencies (ms)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["latency_ms"])
        for v in latencies_ms:
            w.writerow([f"{v:.4f}"])

    print("\n=== Benchmark Results ===")
    print(json.dumps(stats, indent=2))
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8000", help="Base URL for API server")
    ap.add_argument("--requests", type=int, default=200, help="Total number of requests (or batches if --batch>1)")
    ap.add_argument("--concurrency", type=int, default=20, help="Concurrent workers")
    ap.add_argument("--batch", type=int, default=1, help="Batch size per request (uses 'texts' instead of 'text')")
    args = ap.parse_args()

    asyncio.run(run_benchmark(
        total_requests=args.requests,
        concurrency=args.concurrency,
        server_url=args.server,
        batch=args.batch,
    ))

if __name__ == "__main__":
    main()