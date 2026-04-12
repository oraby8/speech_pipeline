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
    assert audio.dtype == np.float32


def test_audio_loader_missing_file():
    loader = AudioLoader()
    with pytest.raises(FileNotFoundError):
        loader.process(None, None, file_path="nonexistent_file.wav")


def test_loudness_normalizer():
    normalizer = LoudnessNormalizer(target_lufs=-23.0)
    # Generate 1 second of random noise (to have non-inf loudness)
    np.random.seed(42)
    audio_in = np.random.randn(16000).astype(np.float32) * 0.1
    audio_out, sr_out, kwargs = normalizer.process(audio_in, 16000)

    assert sr_out == 16000
    assert not np.isnan(audio_out).any()


def test_loudness_normalizer_short_audio():
    normalizer = LoudnessNormalizer(target_lufs=-23.0)
    # Short audio (< 400ms)
    audio_in = np.ones(1000)  # 1000 samples at 16000 Hz = 62.5ms
    audio_out, sr_out, kwargs = normalizer.process(audio_in, 16000)

    assert sr_out == 16000
    # Should just return original audio without crashing
    assert np.array_equal(audio_out, audio_in)


def test_loudness_normalizer_silence():
    normalizer = LoudnessNormalizer(target_lufs=-23.0)
    # 1 second of absolute silence
    audio_in = np.zeros(16000)
    audio_out, sr_out, kwargs = normalizer.process(audio_in, 16000)

    assert sr_out == 16000
    assert not np.isnan(audio_out).any()
    # Should just return silence
    assert np.array_equal(audio_out, audio_in)


def test_silence_trimmer():
    trimmer = SilenceTrimmer(top_db=30)
    # Create an array with silence at start and end, and signal in middle
    silence = np.zeros(8000)
    signal = np.ones(8000) * 0.5
    audio_in = np.concatenate([silence, signal, silence])

    audio_out, sr_out, kwargs = trimmer.process(audio_in, 16000)

    assert sr_out == 16000
    assert len(audio_out) < len(audio_in)
    assert len(audio_out) > 0


def test_resampler():
    resampler = Resampler(target_sr=8000)
    audio_in = np.zeros(16000)
    audio_out, sr_out, kwargs = resampler.process(audio_in, 16000)

    assert sr_out == 8000
    assert len(audio_out) == 8000
