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
