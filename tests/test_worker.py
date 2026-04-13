import pytest
from unittest.mock import patch, MagicMock, mock_open

from src.worker import init_pipeline, worker_process
import multiprocessing
import os
import json


def test_init_pipeline():
    config = {
        "output_dir": "test_out",
        "steps": [
            {"name": "load"},
            {"name": "normalize", "lufs": -20.0},
            {"name": "trim_silence", "top_db": 40},
            {"name": "resample", "target_sr": 16000},
            {"name": "save"},
        ],
    }

    with (
        patch("src.modules.cpu.AudioLoader") as mock_loader,
        patch("src.modules.cpu.LoudnessNormalizer") as mock_norm,
        patch("src.modules.cpu.SilenceTrimmer") as mock_trim,
        patch("src.modules.cpu.Resampler") as mock_resample,
        patch("src.modules.io.AudioWriter") as mock_writer,
    ):
        mock_loader.return_value = MagicMock()
        mock_norm.return_value = MagicMock()
        mock_trim.return_value = MagicMock()
        mock_resample.return_value = MagicMock()
        mock_writer.return_value = MagicMock()

        pipeline = init_pipeline(config)

        assert len(pipeline) == 5
        mock_norm.assert_called_with(target_lufs=-20.0)
        mock_trim.assert_called_with(top_db=40)
        mock_resample.assert_called_with(target_sr=16000)
        mock_writer.assert_called_with(output_dir="test_out")


def test_init_pipeline_unknown_step():
    config = {"steps": [{"name": "unknown_step"}]}
    with pytest.raises(ValueError, match="Unknown pipeline step: 'unknown_step'"):
        init_pipeline(config)


@patch("src.worker.init_pipeline")
def test_worker_process_success(mock_init):
    mock_step1 = MagicMock()
    # step.process returns audio, sr, kwargs
    mock_step1.process.return_value = (
        None,
        None,
        {"output": {"file": "test.wav", "status": "ok"}},
    )
    mock_init.return_value = [mock_step1]

    config = {"input_dir": "test_in"}
    queue = MagicMock()
    # Provide one file, then sentinel
    queue.get.side_effect = ["test_file.wav", None]

    result_queue = MagicMock()
    log_lock = MagicMock()

    worker_process(
        worker_id=0,
        num_gpus=0,
        config=config,
        queue=queue,
        error_log_path="error.log",
        result_queue=result_queue,
        log_lock=log_lock,
    )

    # Assert processing occurred
    mock_step1.process.assert_called_once()
    args, kwargs = mock_step1.process.call_args
    assert kwargs["file_path"] == "test_file.wav"
    assert kwargs["input_dir"] == "test_in"

    # Assert result put to queue
    result_queue.put.assert_called_once_with({"file": "test.wav", "status": "ok"})


@patch("src.worker.init_pipeline")
@patch("builtins.open", new_callable=mock_open)
def test_worker_process_initialization_failure(mock_file, mock_init):
    mock_init.side_effect = ValueError("Test init error")

    config = {}
    queue = MagicMock()
    result_queue = MagicMock()
    log_lock = MagicMock()

    worker_process(
        worker_id=1,
        num_gpus=0,
        config=config,
        queue=queue,
        error_log_path="error.log",
        result_queue=result_queue,
        log_lock=log_lock,
    )

    # Assert fatal message put to result_queue
    assert result_queue.put.called
    put_arg = result_queue.put.call_args[0][0]
    assert put_arg["worker_id"] == 1
    assert "Test init error" in put_arg["error"]
    assert put_arg["fatal"] is True

    # Assert error logged to file
    mock_file.assert_called_once_with("error.log", "a")
    log_lock.__enter__.assert_called()
