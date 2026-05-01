from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF
from silero_vad import get_speech_timestamps, load_silero_vad


class AudioLoadError(Exception):
    """Raised when an audio file cannot be decoded by any available backend."""


@dataclass
class SpeechSegment:
    start: float
    end: float
    audio: np.ndarray

    @property
    def duration(self) -> float:
        return self.end - self.start


class SileroVAD:
    SAMPLE_RATE = 16000

    def __init__(
        self,
        threshold: float = 0.7,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        speech_pad_ms: int = 30,
    ):
        try:
            self.model = load_silero_vad()
        except Exception as e:
            raise RuntimeError(f"Failed to load Silero VAD model: {e}") from e
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms

    def load_audio(self, path: Union[str, Path]) -> torch.Tensor:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        # Try soundfile first (fast for WAV/FLAC). Fall back to torchaudio for
        # formats soundfile/libsndfile can't handle on this platform (e.g. MP3
        # on older libsndfile builds).
        data, sr = self._load_with_soundfile(path)
        if data is None:
            data, sr = self._load_with_torchaudio(path)
        if data is None:
            raise AudioLoadError(
                f"Could not decode '{path}'. Supported formats depend on the "
                f"installed libsndfile / torchaudio backends. For MP3, ensure "
                f"ffmpeg is installed or use WAV/FLAC."
            )

        if data.ndim > 1:
            data = data.mean(axis=1)
        waveform = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        if sr != self.SAMPLE_RATE:
            waveform = AF.resample(waveform, orig_freq=sr, new_freq=self.SAMPLE_RATE)
        return waveform

    @staticmethod
    def _load_with_soundfile(path: Path):
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            return data, sr
        except Exception:
            return None, None

    @staticmethod
    def _load_with_torchaudio(path: Path):
        try:
            wav, sr = torchaudio.load(str(path))
            return wav.numpy().T.astype(np.float32), sr
        except Exception:
            return None, None

    def detect(self, audio: Union[str, Path, torch.Tensor]) -> List[SpeechSegment]:
        if isinstance(audio, (str, Path)):
            waveform = self.load_audio(audio)
        else:
            waveform = audio.float() if isinstance(audio, torch.Tensor) else audio

        if waveform.numel() == 0:
            return []

        timestamps = get_speech_timestamps(
            waveform,
            self.model,
            sampling_rate=self.SAMPLE_RATE,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms,
        )

        np_waveform = waveform.cpu().numpy() if isinstance(waveform, torch.Tensor) else waveform
        segments = []
        for ts in timestamps:
            start_sample, end_sample = ts["start"], ts["end"]
            segments.append(
                SpeechSegment(
                    start=start_sample / self.SAMPLE_RATE,
                    end=end_sample / self.SAMPLE_RATE,
                    audio=np_waveform[start_sample:end_sample].astype(np.float32),
                )
            )
        return segments
