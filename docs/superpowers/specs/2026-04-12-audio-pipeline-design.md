# Stage 0 Audio Data Preprocessing Pipeline Design

## 1. Overview
A modular, GPU-accelerated, scalable Stage 0 audio preprocessing pipeline for large-scale datasets. It prepares raw audio for downstream tasks (ASR, TTS, etc.) through denoising, normalization, trimming, diarization, and resampling.

## 2. Architecture & Orchestration
Target execution environment is a single-node Multi-GPU machine.
- **Multiprocessing**: The orchestrator spawns `N` worker processes. Each process is assigned to a specific GPU via the `CUDA_VISIBLE_DEVICES` environment variable. 
- **Queue-based Distribution**: A master process traverses the input directory, identifies all valid audio files, and enqueues their absolute paths into a `multiprocessing.Queue`.
- **Worker Execution**: Workers continually pop file paths from the queue. Because each worker runs as a separate process, it will independently initialize its own instances of GPU models (DeepFilterNet, PyAnnote) directly into VRAM, maximizing throughput and isolation.

## 3. Data Flow & Modules
The pipeline passes audio representations (typically NumPy arrays) sequentially through configured modules.

1. **AudioLoader**: Reads the audio file.
2. **DeepFilterNetDenoise**: Neural denoising using DeepFilterNet (GPU).
3. **LoudnessNormalizer**: EBU R128 loudness normalization to -23 LUFS (CPU).
4. **SilenceTrimmer**: Trims silence using `librosa.effects.trim` (CPU).
5. **PyAnnoteDiarization**: Diarization and segmentation via `pyannote/speaker-diarization-3.1` (GPU). Returns crop boundaries and speaker IDs.
6. **Resampler**: Resamples audio to a target sample rate (e.g., 22050Hz or 44100Hz) via `librosa.resample` (CPU).
7. **AudioWriter**: Slices the array based on diarization boundaries and outputs the processed files. Output directory structure mirrors the input structure. Filenames are suffixed with speaker IDs and chunk timestamps.

## 4. Configuration
A configuration file (`config.yaml`) drives the pipeline, ensuring modularity.

```yaml
pipeline:
  input_dir: "/data/raw_audio"
  output_dir: "/data/processed_audio"
  num_workers: 4 # typically matches the number of GPUs
  
  steps:
    - name: "load"
    - name: "denoise"
    - name: "normalize"
      lufs: -23
    - name: "trim_silence"
      top_db: 30
    - name: "diarize"
      hf_token: "YOUR_HF_TOKEN"
    - name: "resample"
      target_sr: 22050
    - name: "save"
```

## 5. Fault Tolerance
- A global `try-except` wrapper surrounds the file processing logic within the worker loop.
- Corrupted files, failed model inferences, or I/O errors are caught.
- Failures do not crash the worker. The error and stack trace are appended to a `failed_files.jsonl` log file, allowing for easy identification and reprocessing of problematic files.

## output 
    should be in json format with new audio path and audio length in secounds 