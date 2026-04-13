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
    init_df = lambda: (None, None, None)
    load_audio = None
    save_audio = None

try:
    from pyannote.audio import Pipeline
except ImportError:
    Pipeline = None


class DeepFilterNetModule(AudioModule):
    def __init__(self):
        if enhance is None:
            raise ImportError("deepfilternet is not installed")
        self.model, self.df_state, _ = init_df()

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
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
            "pyannote/speaker-diarization-3.1", token=hf_token
        )

        if torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.pipeline.to(torch.device("mps"))

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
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

            segments.append(
                {
                    "speaker_id": speaker,
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                }
            )

        kwargs["diarization"] = segments
        return audio, sr, kwargs
