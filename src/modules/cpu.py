import os
import numpy as np
import soundfile as sf
import librosa
import pyloudnorm as pyln
from .base import AudioModule
from typing import Tuple, Dict, Any


class AudioLoader(AudioModule):
    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        file_path = kwargs.get("file_path")
        if not file_path:
            raise ValueError("AudioLoader requires 'file_path' in kwargs")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        audio_data, sample_rate = sf.read(file_path, dtype="float32")

        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        return audio_data, sample_rate, kwargs


class LoudnessNormalizer(AudioModule):
    def __init__(self, target_lufs: float = -23.0):
        self.target_lufs = target_lufs

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        if len(audio) < 0.4 * sr:
            return audio, sr, kwargs

        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio)

        if np.isinf(loudness):
            return audio, sr, kwargs

        normalized = pyln.normalize.loudness(audio, loudness, self.target_lufs)
        return normalized, sr, kwargs


class SilenceTrimmer(AudioModule):
    def __init__(self, top_db: int = 30):
        self.top_db = top_db

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        trimmed, _ = librosa.effects.trim(audio, top_db=self.top_db)
        return trimmed, sr, kwargs


class Resampler(AudioModule):
    def __init__(self, target_sr: int):
        self.target_sr = target_sr

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        if sr == self.target_sr:
            return audio, sr, kwargs

        resampled = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
        return resampled, self.target_sr, kwargs
