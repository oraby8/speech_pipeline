import os
import numpy as np
import soundfile as sf
from typing import Tuple, Dict, Any
from .base import AudioModule


class AudioWriter(AudioModule):
    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        input_path = kwargs.get("file_path")
        input_dir = kwargs.get("input_dir")

        if not input_path or not input_dir:
            raise ValueError(
                "AudioWriter requires 'file_path' and 'input_dir' in kwargs"
            )

        # Calculate relative path to maintain directory structure
        rel_path = os.path.relpath(input_path, input_dir)
        if rel_path.startswith(".."):
            raise ValueError(
                f"input_path must be a subpath of input_dir. Got rel_path: {rel_path}"
            )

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
            output_metadata.append(
                {"audio_path": out_file, "length_sec": round(length_sec, 3)}
            )
        else:
            for seg in segments:
                start_idx = seg["start_sample"]
                end_idx = seg["end_sample"]
                speaker = seg["speaker_id"]

                start_sec = start_idx / sr
                end_sec = end_idx / sr

                chunk = audio[start_idx:end_idx]

                # Prevent writing out empty files if indices are completely out of bounds
                if len(chunk) == 0:
                    continue

                # Calculate actual written length, mitigating out-of-bounds `end_idx` scenarios
                length_sec = len(chunk) / sr

                # Format: original_speaker_start-end.wav
                out_name = f"{base_name}_{speaker}_{start_sec:.2f}-{end_sec:.2f}.wav"
                out_file = os.path.join(target_dir, out_name)

                sf.write(out_file, chunk, sr)
                output_metadata.append(
                    {"audio_path": out_file, "length_sec": round(length_sec, 3)}
                )

        # Return a copy to avoid mutating the original dictionary reference
        out_kwargs = kwargs.copy()
        out_kwargs["output"] = output_metadata
        return audio, sr, out_kwargs
