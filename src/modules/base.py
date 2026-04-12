from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Dict, Any


class AudioModule(ABC):
    @abstractmethod
    def process(
        self, audio: np.ndarray, sr: int, **kwargs
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """
        Process the audio array.
        Returns:
            Tuple containing:
            - Modified audio array
            - Sample rate (may be modified by resampler)
            - kwargs dictionary with any added metadata
        """
        pass
