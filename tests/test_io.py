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
            {"speaker_id": "SPEAKER_01", "start_sample": 8000, "end_sample": 16000},
        ],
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


def test_audio_writer_no_diarization(tmp_path):
    output_dir = tmp_path / "out"
    writer = AudioWriter(output_dir=str(output_dir))

    audio = np.zeros(16000)
    # Simulate a file without diarization
    kwargs = {
        "file_path": "/data/in/speaker1/test.wav",
        "input_dir": "/data/in",
    }

    # Process
    out_audio, out_sr, out_kwargs = writer.process(audio, 16000, **kwargs)

    # Check physical file
    out_path = output_dir / "speaker1/test.wav"
    assert out_path.exists()

    # Check JSON output format metadata
    assert "output" in out_kwargs
    outputs = out_kwargs["output"]
    assert len(outputs) == 1
    assert outputs[0]["audio_path"] == str(out_path)
    assert outputs[0]["length_sec"] == 1.0


def test_audio_writer_out_of_bounds(tmp_path):
    output_dir = tmp_path / "out"
    writer = AudioWriter(output_dir=str(output_dir))

    audio = np.zeros(16000)
    kwargs = {
        "file_path": "/data/in/speaker1/test.wav",
        "input_dir": "/data/in",
        "diarization": [
            {
                "speaker_id": "SPEAKER_00",
                "start_sample": 10000,
                "end_sample": 20000,
            },  # Out of bounds
            {
                "speaker_id": "SPEAKER_01",
                "start_sample": 20000,
                "end_sample": 30000,
            },  # Completely out of bounds
        ],
    }

    out_audio, out_sr, out_kwargs = writer.process(audio, 16000, **kwargs)

    # Should only create one file with length corresponding to actual chunk
    assert len(out_kwargs["output"]) == 1
    assert out_kwargs["output"][0]["length_sec"] == 0.375  # (16000-10000) / 16000


def test_audio_writer_path_traversal():
    writer = AudioWriter(output_dir="/out")
    audio = np.zeros(1600)
    kwargs = {
        "file_path": "/data/other/test.wav",
        "input_dir": "/data/in",  # Different branch
    }

    with pytest.raises(ValueError, match="must be a subpath"):
        writer.process(audio, 16000, **kwargs)
