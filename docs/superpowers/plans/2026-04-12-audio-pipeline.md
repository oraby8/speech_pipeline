# Stage 0 Audio Preprocessing Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular, multi-GPU accelerated, config-driven Python pipeline to preprocess large-scale audio datasets using DeepFilterNet and PyAnnote.

**Architecture:** A master process discovers audio files and pushes them to a multiprocessing Queue. N worker processes pinned to specific GPUs pull from the Queue, initialize models into VRAM, and process audio through a modular sequence of steps, outputting JSON metadata.

**Tech Stack:** Python 3.10+, multiprocessing, PyTorch, deepfilternet, pyannote.audio, librosa, pyloudnorm, soundfile, pyyaml, pytest.

---

### Task 1: Setup Project & Configuration Parser

**Files:**
- Create: `requirements.txt`
- Create: `src/config.py`
- Create: `tests/test_config.py`
- Create: `pytest.ini`

- [ ] **Step 1: Write project requirements and test config**

```bash
cat << 'EOF' > requirements.txt
torch
torchaudio
librosa
soundfile
pyloudnorm
deepfilternet
pyannote.audio
pyyaml
tqdm
pytest
EOF
```

```bash
cat << 'EOF' > pytest.ini
[pytest]
testpaths = tests
pythonpath = .
EOF
```

- [ ] **Step 2: Write failing test for config parser**

```python
# tests/test_config.py
import pytest
from src.config import parse_config

def test_parse_config(tmp_path):
    config_content = """
    pipeline:
      input_dir: "/data/in"
      output_dir: "/data/out"
      num_workers: 4
      steps:
        - name: "load"
        - name: "normalize"
          lufs: -23
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content)
    
    cfg = parse_config(str(config_path))
    assert cfg["input_dir"] == "/data/in"
    assert cfg["num_workers"] == 4
    assert len(cfg["steps"]) == 2
    assert cfg["steps"][1]["lufs"] == -23
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'src.config')

- [ ] **Step 4: Implement config parser**

```python
# src/config.py
import yaml
import os

def parse_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)
        
    pipeline_cfg = data.get("pipeline", {})
    if "input_dir" not in pipeline_cfg or "output_dir" not in pipeline_cfg:
        raise ValueError("Config must specify input_dir and output_dir")
        
    return pipeline_cfg
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pytest.ini tests/test_config.py src/config.py
git commit -m "feat: setup project requirements and config parser"
```

---

### Task 2: Base Module Interface

**Files:**
- Create: `src/modules/base.py`
- Create: `tests/test_base_module.py`

- [ ] **Step 1: Write failing test for base module**

```python
# tests/test_base_module.py
import pytest
import numpy as np
from src.modules.base import AudioModule

def test_audio_module_interface():
    class DummyModule(AudioModule):
        def process(self, audio, sr, **kwargs):
            return audio * 2, sr, kwargs
            
    mod = DummyModule()
    audio_in = np.array([1.0, 2.0])
    audio_out, sr_out, metadata = mod.process(audio_in, 16000, key="value")
    
    np.testing.assert_array_equal(audio_out, np.array([2.0, 4.0]))
    assert sr_out == 16000
    assert metadata["key"] == "value"

def test_audio_module_enforces_process():
    class IncompleteModule(AudioModule):
        pass
        
    with pytest.raises(TypeError):
        IncompleteModule()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_base_module.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'src.modules')

- [ ] **Step 3: Implement base module**

```python
# src/modules/__init__.py
# (Leave empty)
```

```python
# src/modules/base.py
from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Dict, Any

class AudioModule(ABC):
    @abstractmethod
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """
        Process the audio array.
        Returns:
            Tuple containing:
            - Modified audio array
            - Sample rate (may be modified by resampler)
            - kwargs dictionary with any added metadata
        """
        pass
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_base_module.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_base_module.py src/modules/__init__.py src/modules/base.py
git commit -m "feat: define base AudioModule interface"
```

---

### Task 3: Implement CPU Modules (Loader, Normalizer, Trimmer, Resampler)

**Files:**
- Create: `src/modules/cpu.py`
- Create: `tests/test_cpu_modules.py`

- [ ] **Step 1: Write failing tests for CPU modules**

```python
# tests/test_cpu_modules.py
import pytest
import numpy as np
import os
import soundfile as sf
from src.modules.cpu import AudioLoader, LoudnessNormalizer, SilenceTrimmer, Resampler

def test_audio_loader(tmp_path):
    test_file = tmp_path / "test.wav"
    sf.write(str(test_file), np.zeros(16000), 16000)
    
    loader = AudioLoader()
    # We pass None for audio to the loader since it reads from kwargs['file_path']
    audio, sr, kwargs = loader.process(None, None, file_path=str(test_file))
    
    assert audio.shape == (16000,)
    assert sr == 16000

def test_resampler():
    resampler = Resampler(target_sr=8000)
    audio_in = np.zeros(16000)
    audio_out, sr_out, kwargs = resampler.process(audio_in, 16000)
    
    assert sr_out == 8000
    assert len(audio_out) == 8000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cpu_modules.py -v`
Expected: FAIL (No module named 'src.modules.cpu')

- [ ] **Step 3: Implement CPU Modules**

```python
# src/modules/cpu.py
import numpy as np
import soundfile as sf
import librosa
import pyloudnorm as pyln
from .base import AudioModule
from typing import Tuple, Dict, Any

class AudioLoader(AudioModule):
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        file_path = kwargs.get("file_path")
        if not file_path:
            raise ValueError("AudioLoader requires 'file_path' in kwargs")
        
        audio_data, sample_rate = sf.read(file_path)
        
        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
            
        return audio_data, sample_rate, kwargs

class LoudnessNormalizer(AudioModule):
    def __init__(self, target_lufs: float = -23.0):
        self.target_lufs = target_lufs
        
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio)
        normalized = pyln.normalize.loudness(audio, loudness, self.target_lufs)
        return normalized, sr, kwargs

class SilenceTrimmer(AudioModule):
    def __init__(self, top_db: int = 30):
        self.top_db = top_db
        
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        trimmed, _ = librosa.effects.trim(audio, top_db=self.top_db)
        return trimmed, sr, kwargs

class Resampler(AudioModule):
    def __init__(self, target_sr: int):
        self.target_sr = target_sr
        
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        if sr == self.target_sr:
            return audio, sr, kwargs
            
        resampled = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
        return resampled, self.target_sr, kwargs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cpu_modules.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_cpu_modules.py src/modules/cpu.py
git commit -m "feat: implement CPU modules for load, normalize, trim, resample"
```

---

### Task 4: Audio Writer & JSON Metadata Output

**Files:**
- Create: `src/modules/io.py`
- Create: `tests/test_io.py`

- [ ] **Step 1: Write failing test for AudioWriter**

```python
# tests/test_io.py
import pytest
import numpy as np
import os
import json
import soundfile as sf
from src.modules.io import AudioWriter

def test_audio_writer(tmp_path):
    output_dir = tmp_path / "out"
    writer = AudioWriter(output_dir=str(output_dir))
    
    audio = np.zeros(16000)
    # Simulate a file that had diarization applied
    kwargs = {
        "file_path": "/data/in/speaker1/test.wav",
        "input_dir": "/data/in",
        "diarization": [
            {"speaker_id": "SPEAKER_00", "start_sample": 0, "end_sample": 8000},
            {"speaker_id": "SPEAKER_01", "start_sample": 8000, "end_sample": 16000}
        ]
    }
    
    # Process
    out_audio, out_sr, out_kwargs = writer.process(audio, 16000, **kwargs)
    
    # Check physical files
    out_path_00 = output_dir / "speaker1/test_SPEAKER_00_0.00-0.50.wav"
    out_path_01 = output_dir / "speaker1/test_SPEAKER_01_0.50-1.00.wav"
    
    assert out_path_00.exists()
    assert out_path_01.exists()
    
    # Check JSON output format metadata
    assert "output" in out_kwargs
    outputs = out_kwargs["output"]
    assert len(outputs) == 2
    assert outputs[0]["audio_path"] == str(out_path_00)
    assert outputs[0]["length_sec"] == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_io.py -v`
Expected: FAIL (No module named 'src.modules.io')

- [ ] **Step 3: Implement AudioWriter**

```python
# src/modules/io.py
import os
import numpy as np
import soundfile as sf
from typing import Tuple, Dict, Any
from .base import AudioModule

class AudioWriter(AudioModule):
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        input_path = kwargs.get("file_path")
        input_dir = kwargs.get("input_dir")
        
        if not input_path or not input_dir:
            raise ValueError("AudioWriter requires 'file_path' and 'input_dir' in kwargs")
            
        # Calculate relative path to maintain directory structure
        rel_path = os.path.relpath(input_path, input_dir)
        base_name = os.path.splitext(os.path.basename(rel_path))[0]
        dir_name = os.path.dirname(rel_path)
        
        target_dir = os.path.join(self.output_dir, dir_name)
        os.makedirs(target_dir, exist_ok=True)
        
        segments = kwargs.get("diarization")
        output_metadata = []
        
        # If no diarization, save the whole file
        if not segments:
            out_file = os.path.join(target_dir, f"{base_name}.wav")
            sf.write(out_file, audio, sr)
            length_sec = len(audio) / sr
            output_metadata.append({"audio_path": out_file, "length_sec": round(length_sec, 3)})
        else:
            for seg in segments:
                start_idx = seg["start_sample"]
                end_idx = seg["end_sample"]
                speaker = seg["speaker_id"]
                
                start_sec = start_idx / sr
                end_sec = end_idx / sr
                length_sec = end_sec - start_sec
                
                chunk = audio[start_idx:end_idx]
                
                # Format: original_speaker_start-end.wav
                out_name = f"{base_name}_{speaker}_{start_sec:.2f}-{end_sec:.2f}.wav"
                out_file = os.path.join(target_dir, out_name)
                
                sf.write(out_file, chunk, sr)
                output_metadata.append({"audio_path": out_file, "length_sec": round(length_sec, 3)})
                
        kwargs["output"] = output_metadata
        return audio, sr, kwargs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_io.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_io.py src/modules/io.py
git commit -m "feat: implement AudioWriter with JSON metadata output formatting"
```

---

### Task 5: Mock GPU Modules (DeepFilterNet & PyAnnote)

> **Note:** To keep tests fast and avoid heavy downloads in CI/dev environments, we implement the interface and mock the actual neural networks in tests, but write the correct implementation.

**Files:**
- Create: `src/modules/gpu.py`
- Create: `tests/test_gpu_modules.py`

- [ ] **Step 1: Write tests for GPU module structures using mocks**

```python
# tests/test_gpu_modules.py
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.modules.gpu import DeepFilterNetModule, PyAnnoteDiarizationModule

@patch('src.modules.gpu.enhance')
@patch('src.modules.gpu.load_audio')
def test_deepfilternet(mock_load, mock_enhance):
    # Mocking DFN
    mock_enhance.return_value = np.zeros((1, 48000))
    
    dfn = DeepFilterNetModule()
    audio = np.zeros(16000)
    out_audio, sr, kwargs = dfn.process(audio, 16000)
    
    # We expect sr to be 48000 as DeepFilterNet operates at 48k
    assert sr == 48000
    assert out_audio.shape == (48000,)

@patch('src.modules.gpu.Pipeline')
def test_pyannote(mock_pipeline_cls):
    # Setup mock pipeline
    mock_pipeline = MagicMock()
    mock_pipeline_cls.from_pretrained.return_value = mock_pipeline
    
    # Mock return value of pipeline (annotation object)
    mock_annotation = MagicMock()
    mock_track = MagicMock()
    mock_track.start = 0.0
    mock_track.end = 1.0
    mock_annotation.itertracks.return_value = [((mock_track, "track_1", "SPEAKER_00"))]
    mock_pipeline.return_value = mock_annotation
    
    diarize = PyAnnoteDiarizationModule(hf_token="fake")
    audio = np.zeros(16000)
    out_audio, sr, kwargs = diarize.process(audio, 16000)
    
    assert "diarization" in kwargs
    segments = kwargs["diarization"]
    assert len(segments) == 1
    assert segments[0]["speaker_id"] == "SPEAKER_00"
    assert segments[0]["start_sample"] == 0
    assert segments[0]["end_sample"] == 16000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_gpu_modules.py -v`
Expected: FAIL

- [ ] **Step 3: Implement GPU Modules**

```python
# src/modules/gpu.py
import numpy as np
import torch
import librosa
from typing import Tuple, Dict, Any
from .base import AudioModule

# Lazy imports for heavy ML libraries
try:
    from df.enhance import enhance, init_df, load_audio, save_audio
except ImportError:
    enhance = None

try:
    from pyannote.audio import Pipeline
except ImportError:
    Pipeline = None

class DeepFilterNetModule(AudioModule):
    def __init__(self):
        if enhance is None:
            raise ImportError("deepfilternet is not installed")
        self.model, self.df_state, _ = init_df()
        
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        # DeepFilterNet expects torch tensor in shape (channels, samples) and usually 48kHz
        if sr != 48000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=48000)
            sr = 48000
            
        audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(torch.float32)
        
        # enhance
        enhanced_tensor = enhance(self.model, self.df_state, audio_tensor)
        enhanced_audio = enhanced_tensor.squeeze().cpu().numpy()
        
        return enhanced_audio, sr, kwargs

class PyAnnoteDiarizationModule(AudioModule):
    def __init__(self, hf_token: str):
        if Pipeline is None:
            raise ImportError("pyannote.audio is not installed")
        
        # Load pipeline and send to GPU if available
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token
        )
        
        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
            
    def process(self, audio: np.ndarray, sr: int, **kwargs) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        # pyannote expects (channels, samples)
        audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(torch.float32)
        
        # Run inference
        diarization = self.pipeline({"waveform": audio_tensor, "sample_rate": sr})
        
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start_sample = int(turn.start * sr)
            end_sample = int(turn.end * sr)
            # bound checking
            start_sample = max(0, start_sample)
            end_sample = min(len(audio), end_sample)
            
            segments.append({
                "speaker_id": speaker,
                "start_sample": start_sample,
                "end_sample": end_sample
            })
            
        kwargs["diarization"] = segments
        return audio, sr, kwargs
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_gpu_modules.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_gpu_modules.py src/modules/gpu.py
git commit -m "feat: implement GPU modules for DeepFilterNet and PyAnnote"
```

---

### Task 6: Worker Logic

**Files:**
- Create: `src/worker.py`

- [ ] **Step 1: Implement the Multiprocessing Worker**

```python
# src/worker.py
import os
import json
import traceback
from typing import Dict, Any
import multiprocessing

# We import modules locally inside the worker to avoid CUDA fork issues
def init_pipeline(config: Dict[str, Any]):
    from src.modules.cpu import AudioLoader, LoudnessNormalizer, SilenceTrimmer, Resampler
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
            
    return pipeline

def worker_process(worker_id: int, num_gpus: int, config: Dict[str, Any], queue: multiprocessing.Queue, error_log_path: str, result_queue: multiprocessing.Queue):
    # Pin GPU
    if num_gpus > 0:
        gpu_id = worker_id % num_gpus
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
    try:
        pipeline_steps = init_pipeline(config)
    except Exception as e:
        print(f"Worker {worker_id} failed to initialize: {e}")
        return

    while True:
        file_path = queue.get()
        if file_path is None: # Sentinel value to shutdown
            break
            
        try:
            audio = None
            sr = None
            kwargs = {
                "file_path": file_path,
                "input_dir": config["input_dir"]
            }
            
            for step in pipeline_steps:
                audio, sr, kwargs = step.process(audio, sr, **kwargs)
                
            # Emit metadata back to master
            if "output" in kwargs:
                result_queue.put(kwargs["output"])
                
        except Exception as e:
            error_data = {
                "file_path": file_path,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
            with open(error_log_path, "a") as f:
                f.write(json.dumps(error_data) + "\n")
```

- [ ] **Step 2: Commit Worker**

```bash
git add src/worker.py
git commit -m "feat: implement multiprocessing worker logic"
```

---

### Task 7: Master Orchestrator

**Files:**
- Create: `src/main.py`

- [ ] **Step 1: Implement the main entrypoint**

```python
# src/main.py
import os
import argparse
import multiprocessing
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
    
    # Setup queues
    ctx = multiprocessing.get_context("spawn") # Use spawn for CUDA safety
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    
    for f in files:
        task_queue.put(f)
        
    for _ in range(num_workers):
        task_queue.put(None) # Sentinels
        
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Detected {num_gpus} GPUs. Spawning {num_workers} workers.")
    
    processes = []
    for i in range(num_workers):
        p = ctx.Process(target=worker_process, args=(i, num_gpus, config, task_queue, error_log_path, result_queue))
        p.start()
        processes.append(p)
        
    # Result collection with TQDM
    processed_count = 0
    with open(metadata_out_path, "a") as meta_file:
        with tqdm(total=len(files)) as pbar:
            while processed_count < len(files):
                try:
                    # Non-blocking get with timeout to allow checking if workers died
                    result = result_queue.get(timeout=1.0)
                    for output in result:
                        meta_file.write(json.dumps(output) + "\n")
                    processed_count += 1
                    pbar.update(1)
                except multiprocessing.queues.Empty:
                    # Check if all processes are dead
                    if all(not p.is_alive() for p in processes):
                        print("\nAll workers died unexpectedly.")
                        break
                        
    for p in processes:
        p.join()
        
    print("Processing complete.")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit Main**

```bash
git add src/main.py
git commit -m "feat: implement main orchestrator for multi-gpu execution"
```

---

