import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.modules.gpu import DeepFilterNetModule, PyAnnoteDiarizationModule


@patch("src.modules.gpu.init_df")
@patch("src.modules.gpu.enhance")
@patch("src.modules.gpu.load_audio")
def test_deepfilternet(mock_load, mock_enhance, mock_init_df):
    # Prevent actual model weights from loading
    mock_init_df.return_value = (MagicMock(), MagicMock(), MagicMock())

    # Mock the enhance tensor chain to avoid requiring torch in the test environment
    mock_tensor = MagicMock()
    mock_tensor.squeeze.return_value.cpu.return_value.numpy.return_value = np.zeros(
        48000
    )
    mock_enhance.return_value = mock_tensor

    dfn = DeepFilterNetModule()
    audio = np.zeros(16000)
    out_audio, sr, kwargs = dfn.process(audio, 16000)

    # We expect sr to be 48000 as DeepFilterNet operates at 48k
    assert sr == 48000
    assert out_audio.shape == (48000,)


@patch("src.modules.gpu.Pipeline")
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
