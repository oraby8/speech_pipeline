# src/main.py
import os
import argparse
import multiprocessing
import queue  # Added to access queue.Empty safely
import threading  # Added for the feeder thread
import json
import torch
from tqdm import tqdm
from src.config import parse_config
from src.worker import worker_process


def get_audio_files(input_dir: str):
    supported = {".wav", ".flac"}
    files = []
    for root, _, filenames in os.walk(input_dir):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in supported:
                files.append(os.path.join(root, f))
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    args = parser.parse_args()

    config = parse_config(args.config)
    input_dir = config["input_dir"]
    num_workers = config.get("num_workers", 1)

    if not os.path.exists(config["output_dir"]):
        os.makedirs(config["output_dir"], exist_ok=True)

    error_log_path = os.path.join(config["output_dir"], "failed_files.jsonl")
    metadata_out_path = os.path.join(config["output_dir"], "processed_metadata.jsonl")

    files = get_audio_files(input_dir)
    print(f"Found {len(files)} audio files.")

    if not files:
        print("No audio files to process. Exiting.")
        return

    # Setup queues with a maxsize for memory safety
    ctx = multiprocessing.get_context("spawn")
    task_queue = ctx.Queue(maxsize=10000)
    result_queue = ctx.Queue()
    log_lock = ctx.Lock()

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Detected {num_gpus} GPUs. Spawning {num_workers} workers.")

    # 1. Start workers first to prevent deadlocks
    processes = []
    for i in range(num_workers):
        p = ctx.Process(
            target=worker_process,
            args=(
                i,
                num_gpus,
                config,
                task_queue,
                error_log_path,
                result_queue,
                log_lock,
            ),
        )
        p.start()
        processes.append(p)

    # 2. Use a background thread to safely feed tasks
    def feed_tasks():
        for f in files:
            task_queue.put(f)
        for _ in range(num_workers):
            task_queue.put(None)  # Sentinels

    feeder = threading.Thread(target=feed_tasks)
    feeder.start()

    # Result collection with TQDM
    processed_count = 0
    with open(metadata_out_path, "a") as meta_file:
        with tqdm(total=len(files)) as pbar:
            active_workers = num_workers

            # 3. Robust termination based on active workers rather than processed count
            while active_workers > 0:
                try:
                    result = result_queue.get(timeout=1.0)

                    if isinstance(result, dict) and result.get("fatal"):
                        print(f"\nWorker error: {result.get('error', 'Unknown Error')}")

                    elif isinstance(result, list):
                        for output in result:
                            meta_file.write(json.dumps(output) + "\n")
                        processed_count += 1
                        pbar.update(1)
                except queue.Empty:
                    # Check if workers have naturally finished and exited
                    alive_count = sum(1 for p in processes if p.is_alive())
                    if alive_count < active_workers:
                        active_workers = alive_count

    for p in processes:
        p.join()

    feeder.join()

    print("Processing complete.")


if __name__ == "__main__":
    main()
