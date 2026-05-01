"""Unit and integration tests for the speech pipeline.

These tests avoid downloading the real Whisper / Flan-T5 / Silero models by
exercising the static / pure-Python logic directly and by injecting fake VAD,
ASR, and summarizer components into ``SpeechPipeline``.
"""

import sys
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.asr import Transcription, WhisperASR
from pipeline.pipeline import PipelineResult, SpeechPipeline
from pipeline.summarizer import FlanT5Summarizer, StructuredSummary
from pipeline.vad import SpeechSegment


# ---------- Static / pure-logic tests (no models needed) ----------

def test_speech_segment_duration():
    seg = SpeechSegment(start=1.0, end=3.5, audio=np.zeros(40000, dtype=np.float32))
    assert seg.duration == pytest.approx(2.5)


def test_asr_join_concatenates_with_single_space():
    parts = [
        Transcription(0.0, 1.0, "Hello world."),
        Transcription(1.2, 2.0, "Goodbye."),
    ]
    assert WhisperASR.join(parts) == "Hello world. Goodbye."


def test_asr_join_empty_list():
    assert WhisperASR.join([]) == ""


def test_summarizer_parse_list_handles_multiple_formats():
    raw = "1. First point\n- Second point\n* Third point\n"
    items = FlanT5Summarizer._parse_list(raw)
    assert items == ["First point", "Second point", "Third point"]


def test_summarizer_parse_list_treats_none_as_empty():
    assert FlanT5Summarizer._parse_list("None") == []
    assert FlanT5Summarizer._parse_list("n/a") == []
    assert FlanT5Summarizer._parse_list("") == []


def test_summarizer_split_sentences():
    sents = FlanT5Summarizer._split_sentences("One. Two? Three!")
    assert sents == ["One.", "Two?", "Three!"]


# ---------- Pipeline integration tests with mocked components ----------

def _make_pipeline(min_words: int = 0) -> SpeechPipeline:
    """Build SpeechPipeline without instantiating any real models."""
    pipe = SpeechPipeline.__new__(SpeechPipeline)
    pipe.vad = MagicMock()
    pipe.asr = MagicMock(spec=WhisperASR)
    pipe.summarizer = MagicMock(spec=FlanT5Summarizer)
    pipe.min_words_for_summary = min_words
    return pipe


def test_pipeline_runs_end_to_end_with_mocks(tmp_path):
    audio_file = tmp_path / "fake.wav"
    audio_file.write_bytes(b"\x00")  # Existence check only — VAD is mocked.

    pipe = _make_pipeline(min_words=0)
    pipe.vad.detect.return_value = [
        SpeechSegment(0.0, 1.0, np.zeros(16000, dtype=np.float32))
    ]
    pipe.asr.transcribe_segments.return_value = [
        Transcription(0.0, 1.0, "Hello world this is a test transcript")
    ]
    pipe.asr.join = WhisperASR.join  # use real static method
    pipe.summarizer.summarize.return_value = StructuredSummary(
        topic="Greetings",
        summary="A short greeting was given.",
        key_points=["Said hello"],
        action_items=[],
    )

    result = pipe.run(audio_file)

    assert isinstance(result, PipelineResult)
    assert result.audio_path == str(audio_file)
    assert result.transcript == "Hello world this is a test transcript"
    assert result.summary["topic"] == "Greetings"
    assert result.summary["key_points"] == ["Said hello"]
    pipe.summarizer.summarize.assert_called_once()


def test_pipeline_skips_summary_when_below_threshold(tmp_path):
    audio_file = tmp_path / "fake.wav"
    audio_file.write_bytes(b"\x00")

    pipe = _make_pipeline(min_words=100)
    pipe.vad.detect.return_value = [
        SpeechSegment(0.0, 1.0, np.zeros(16000, dtype=np.float32))
    ]
    pipe.asr.transcribe_segments.return_value = [
        Transcription(0.0, 1.0, "Just a few words here")
    ]
    pipe.asr.join = WhisperASR.join

    result = pipe.run(audio_file)

    pipe.summarizer.summarize.assert_not_called()
    assert result.summary["topic"] == ""
    assert result.summary["summary"] == "Just a few words here"


def test_pipeline_handles_no_speech_segments(tmp_path):
    audio_file = tmp_path / "fake.wav"
    audio_file.write_bytes(b"\x00")

    pipe = _make_pipeline()
    pipe.vad.detect.return_value = []

    result = pipe.run(audio_file)

    assert result.segments == []
    assert result.transcript == ""
    pipe.asr.transcribe_segments.assert_not_called()
    pipe.summarizer.summarize.assert_not_called()


def test_pipeline_raises_on_missing_file():
    pipe = _make_pipeline()
    with pytest.raises(FileNotFoundError):
        pipe.run("/this/file/does/not/exist.wav")


# ---------- Summarizer chunking logic (no real model load) ----------

class _FakeTokenizer:
    """Whitespace tokenizer with the encode/decode shape transformers expects."""

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        # Map each whitespace token to an int id; ids are stable per-call.
        return list(range(len(text.split())))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        # Reconstruction isn't meaningful, but we need a non-empty string.
        return " ".join(["tok"] * len(ids))


def test_summarizer_split_into_chunks_short_input_single_chunk():
    summ = FlanT5Summarizer.__new__(FlanT5Summarizer)
    summ.tokenizer = _FakeTokenizer()
    summ.max_input_tokens = 512
    summ._chunk_token_budget = 432

    text = "This is a short input."
    chunks = summ._split_into_chunks(text)
    assert chunks == [text]


def test_summarizer_split_into_chunks_long_input_splits_on_sentences():
    summ = FlanT5Summarizer.__new__(FlanT5Summarizer)
    summ.tokenizer = _FakeTokenizer()
    summ.max_input_tokens = 512
    summ._chunk_token_budget = 10  # tiny budget to force multiple chunks

    text = "Sentence one is here. Sentence two is here. Sentence three is here. Sentence four is here."
    chunks = summ._split_into_chunks(text)
    assert len(chunks) > 1
    # All chunks should be non-empty and together cover all sentences.
    joined = " ".join(chunks)
    for needle in ["Sentence one", "Sentence two", "Sentence three", "Sentence four"]:
        assert needle in joined


def test_summarizer_summarize_empty_returns_empty_struct():
    summ = FlanT5Summarizer.__new__(FlanT5Summarizer)
    out = summ.summarize("   ")
    assert out.topic == ""
    assert out.summary == ""
    assert out.key_points == []
    assert out.action_items == []


def test_summarizer_dedupes_key_points():
    items = ["Hello", "hello", "World", "world", "World"]
    assert FlanT5Summarizer._dedupe(items) == ["Hello", "World"]
