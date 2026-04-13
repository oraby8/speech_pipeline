import os
import json
import traceback
from typing import Dict, Any
import multiprocessing


# We import modules locally inside the worker to avoid CUDA fork issues
def init_pipeline(config: Dict[str, Any]):
    from src.modules.cpu import (
        AudioLoader,
        LoudnessNormalizer,
        SilenceTrimmer,
        Resampler,
    )
    from src.modules.gpu import DeepFilterNetModule, PyAnnoteDiarizationModule
    from src.modules.io import AudioWriter

    pipeline = []

    for step in config["steps"]:
        name = step["name"]
        if name == "load":
            pipeline.append(AudioLoader())
        elif name == "normalize":
            pipeline.append(LoudnessNormalizer(target_lufs=step.get("lufs", -23.0)))
        elif name == "trim_silence":
            pipeline.append(SilenceTrimmer(top_db=step.get("top_db", 30)))
        elif name == "resample":
            pipeline.append(Resampler(target_sr=step.get("target_sr", 22050)))
        elif name == "denoise":
            pipeline.append(DeepFilterNetModule())
        elif name == "diarize":
            pipeline.append(PyAnnoteDiarizationModule(hf_token=step.get("hf_token")))
        elif name == "save":
            pipeline.append(AudioWriter(output_dir=config["output_dir"]))
        else:
            raise ValueError(f"Unknown pipeline step: '{name}'")

    return pipeline


def worker_process(
    worker_id: int,
    num_gpus: int,
    config: Dict[str, Any],
    queue: multiprocessing.Queue,
    error_log_path: str,
    result_queue: multiprocessing.Queue,
    log_lock: multiprocessing.Lock = None,
):
    # Pin GPU
    if num_gpus > 0:
        gpu_id = worker_id % num_gpus
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        pipeline_steps = init_pipeline(config)
    except Exception as e:
        error_msg = f"Worker {worker_id} failed to initialize: {e}"
        print(error_msg)

        error_data = {
            "worker_id": worker_id,
            "error": error_msg,
            "traceback": traceback.format_exc(),
        }
        error_str = json.dumps(error_data) + "\n"

        if log_lock:
            with log_lock:
                with open(error_log_path, "a") as f:
                    f.write(error_str)
        else:
            with open(error_log_path, "a") as f:
                f.write(error_str)

        result_queue.put({"worker_id": worker_id, "error": error_msg, "fatal": True})
        return

    while True:
        file_path = queue.get()
        if file_path is None:  # Sentinel value to shutdown
            break

        try:
            audio = None
            sr = None
            kwargs = {"file_path": file_path, "input_dir": config["input_dir"]}

            for step in pipeline_steps:
                audio, sr, kwargs = step.process(audio, sr, **kwargs)

            # Emit metadata back to master
            if "output" in kwargs:
                result_queue.put(kwargs["output"])

        except Exception as e:
            error_data = {
                "file_path": file_path,
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            error_str = json.dumps(error_data) + "\n"

            if log_lock:
                with log_lock:
                    with open(error_log_path, "a") as f:
                        f.write(error_str)
            else:
                with open(error_log_path, "a") as f:
                    f.write(error_str)
