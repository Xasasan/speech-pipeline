import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Union

from .asr import Transcription, WhisperASR
from .summarizer import FlanT5Summarizer, StructuredSummary
from .vad import AudioLoadError, SileroVAD, SpeechSegment

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    audio_path: str
    segments: List[dict] = field(default_factory=list)
    transcript: str = ""
    summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class SpeechPipeline:
    def __init__(
        self,
        vad: Optional[SileroVAD] = None,
        asr: Optional[WhisperASR] = None,
        summarizer: Optional[FlanT5Summarizer] = None,
        min_words_for_summary: int = 0,
    ):
        self.vad = vad or SileroVAD()
        self.asr = asr or WhisperASR()
        self.summarizer = summarizer or FlanT5Summarizer()
        self.min_words_for_summary = min_words_for_summary

    def run(self, audio_path: Union[str, Path]) -> PipelineResult:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info("VAD: detecting speech segments in %s", audio_path)
        try:
            segments: List[SpeechSegment] = self.vad.detect(audio_path)
        except AudioLoadError:
            raise
        except Exception as e:
            raise RuntimeError(f"VAD failed on {audio_path}: {e}") from e
        logger.info("VAD: found %d speech segment(s)", len(segments))

        if not segments:
            logger.info("VAD: no speech detected; skipping ASR and summarization")
            return PipelineResult(
                audio_path=str(audio_path),
                segments=[],
                transcript="",
                summary=StructuredSummary("", "", [], []).to_dict(),
            )

        logger.info("ASR: transcribing %d segment(s)", len(segments))
        transcriptions: List[Transcription] = self.asr.transcribe_segments(segments)
        full_transcript = self.asr.join(transcriptions)
        word_count = len(full_transcript.split())
        logger.info("ASR: produced %d words of transcript", word_count)

        if word_count < self.min_words_for_summary:
            logger.info(
                "Summarizer: skipped (transcript has %d words, below %d-word minimum)",
                word_count,
                self.min_words_for_summary,
            )
            summary = StructuredSummary(
                topic="",
                summary=full_transcript,
                key_points=[],
                action_items=[],
            )
        elif not full_transcript:
            summary = StructuredSummary("", "", [], [])
        else:
            logger.info("Summarizer: producing structured summary")
            summary = self.summarizer.summarize(full_transcript)

        return PipelineResult(
            audio_path=str(audio_path),
            segments=[
                {"start": t.start, "end": t.end, "text": t.text} for t in transcriptions
            ],
            transcript=full_transcript,
            summary=summary.to_dict(),
        )
