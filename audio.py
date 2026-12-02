"""Stage 1: audio preprocessing -> 16 kHz mono float32 numpy array."""
import os
import numpy as np
import librosa

SR = 16000


def load_audio(source, denoise: bool = False, sr: int = SR) -> np.ndarray:
    """source: file path (any format ffmpeg can read) or a numpy array sampled at `sr`."""
    if isinstance(source, (str, os.PathLike)):
        y, _ = librosa.load(str(source), sr=SR, mono=True)
    else:
        y = np.asarray(source, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)

    if y.size == 0:
        raise ValueError("Audio is empty")

    if denoise:
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=SR)

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak * 0.95          # peak-normalise
    return y.astype(np.float32)
# Voice-activity detection is done inside Whisper (vad_filter=True) in asr.py.
