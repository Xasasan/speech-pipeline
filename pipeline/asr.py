from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from transformers import pipeline

from .vad import SpeechSegment


@dataclass
class Transcription:
    start: float
    end: float
    text: str


class WhisperASR:
    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_name: str = "openai/whisper-base.en",
        device: Optional[str] = None,
        chunk_length_s: int = 30,
    ):
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        try:
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_name,
                device=device,
                chunk_length_s=chunk_length_s,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Whisper model '{model_name}': {e}"
            ) from e

    def _transcribe_array(self, audio: np.ndarray) -> str:
        if audio is None or audio.size == 0:
            return ""
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        result = self.pipe({"sampling_rate": self.SAMPLE_RATE, "raw": audio})
        return result["text"].strip()

    def transcribe_segments(self, segments: List[SpeechSegment]) -> List[Transcription]:
        transcripts: List[Transcription] = []
        for seg in segments:
            text = self._transcribe_array(seg.audio)
            if text:
                transcripts.append(Transcription(start=seg.start, end=seg.end, text=text))
        return transcripts

    @staticmethod
    def join(transcripts: List[Transcription]) -> str:
        return " ".join(t.text for t in transcripts).strip()
