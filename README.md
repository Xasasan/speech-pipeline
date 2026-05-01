# BB — Speech Processing Pipeline

End-to-end speech processing pipeline that takes a raw audio file and produces a
structured text summary. The pipeline integrates three open-source stages:

1. **Voice Activity Detection** — Silero VAD
2. **Automatic Speech Recognition** — OpenAI Whisper (via 🤗 Transformers)
3. **Summarization** — Google Flan-T5 (via 🤗 Transformers)

Output is a single JSON object with per-segment timestamps, the full transcript,
and a structured summary (topic, summary paragraph, key points, action items).

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9+ is required. CPU-only inference works out of the box; if a CUDA GPU
is available, both Whisper and Flan-T5 will move to it automatically.

For MP3 input you need either `libsndfile >= 1.1.0` (used by the `soundfile`
fast path) or `ffmpeg` available on `PATH` (used by the `torchaudio` fallback).
WAV and FLAC work everywhere.

---

## How to run

The pipeline runs from a single entry point:

```bash
python main.py jfk.flac --verbose
# or, equivalently:
python main.py --input jfk.flac --verbose
```

Useful flags:

| Flag | Default | Purpose |
|---|---|---|
| `--input` / `-i` | — | Audio path (alternative to positional arg) |
| `--output` / `-o` | stdout | Write result JSON to this path |
| `--asr-model` | `openai/whisper-base.en` | Any HuggingFace Whisper variant |
| `--summarizer-model` | `google/flan-t5-base` | Any T5-family HF model |
| `--vad-threshold` | `0.7` | Silero VAD speech-probability threshold |
| `--min-summary-words` | `0` | Skip summarization for transcripts shorter than this |
| `--verbose` / `-v` | off | Per-stage progress logging |

Example with a different Whisper model and an output file:

```bash
python main.py jfk.flac --asr-model openai/whisper-small.en -o out.json
```

---

## Sample output

Running on the bundled `jfk.flac`:

```bash
python main.py jfk.flac --verbose -o result.json
```

Produces [`result.json`](result.json):

```json
{
  "audio_path": "jfk.flac",
  "segments": [
    { "start": 0.322, "end": 2.27,   "text": "And so, my fellow Americans!" },
    { "start": 5.378, "end": 7.646,  "text": "What your country can do for you." },
    { "start": 8.162, "end": 10.558, "text": "Ask what you can do for your country." }
  ],
  "transcript": "And so, my fellow Americans! ... Ask what you can do for your country.",
  "summary": {
    "topic": "...",
    "summary": "...",
    "key_points": [ "..." ],
    "action_items": []
  }
}
```

(The exact wording of the `summary` block depends on the chosen summarizer
model — see *Known limitations* below for `flan-t5-base` caveats on very short
transcripts.)

---

## Tests

```bash
pytest tests/ -v
```

The suite covers VAD/ASR/Summarizer pure logic, summarizer chunking, and three
full pipeline integration tests with mocked components (no model downloads
required).

---

## Architecture

```
audio.wav ─► SileroVAD ─► [SpeechSegment, ...] ─► WhisperASR ─► [Transcription, ...]
                                                                       │
                                                                       ▼
                                                            FlanT5Summarizer
                                                                       │
                                                                       ▼
                                                              StructuredSummary
```

Each stage is an independently importable class in its own module:

| Module | Class | Responsibility |
|---|---|---|
| [`pipeline/vad.py`](pipeline/vad.py) | `SileroVAD` | Audio loading + speech-segment detection |
| [`pipeline/asr.py`](pipeline/asr.py) | `WhisperASR` | Per-segment transcription |
| [`pipeline/summarizer.py`](pipeline/summarizer.py) | `FlanT5Summarizer` | Topic / summary / key points / action items |
| [`pipeline/pipeline.py`](pipeline/pipeline.py) | `SpeechPipeline` | Orchestration + JSON-serializable result |

---

## Design notes

**Why Silero VAD?** Lightweight (one ONNX model, ~2 MB), no external deps,
high-quality, and the `silero-vad` PyPI package exposes `get_speech_timestamps`
which already handles padding, min-duration, and min-silence parameters. The
default threshold of `0.7` errs slightly toward precision (fewer false-positive
speech windows) — for noisy recordings, dropping to `0.5` may help.

**Why Whisper base.en?** It's the smallest model that gets close to
production-quality English ASR while still loading and running in seconds on
CPU. `whisper-tiny.en` is faster but visibly less accurate; `whisper-small.en`
and larger improve accuracy but slow down CPU inference noticeably. The model
is configurable, so users can trade speed for quality without code changes.

**Why Flan-T5-base?** It accepts free-form natural-language instructions
("Identify the main topic of...", "Extract action items..."), which lets a
single model produce four different structured outputs (topic, summary, key
points, action items) without any fine-tuning. Pure summarization models like
`facebook/bart-large-cnn` are stronger on the *summary* field alone but can't
follow extraction instructions for key points / action items, and they are
significantly heavier (~1.6 GB vs ~250 MB). For the assessment's "concise
summary" requirement, Flan-T5-base is a reasonable trade-off; for production,
`flan-t5-large` or a dedicated extraction model would be a stronger choice.

**Chunking strategy.** Transcripts longer than the model's input window
(default 512 tokens minus a prompt budget) are split on sentence boundaries and
greedily packed into chunks. Each chunk is summarized independently in a *map*
step, then the partial summaries are concatenated and summarized again in a
*reduce* step to produce the final summary and topic. Key points and action
items are extracted per-chunk and deduplicated. Sentences that exceed the token
budget on their own fall back to a sliding-token-window split. This is a
classic map-reduce summarization pattern that avoids any single model call
exceeding the input window, while still producing a globally coherent summary.

**Error handling.** Each stage wraps model loading in a `try/except` that
surfaces a clear `RuntimeError` (e.g., `Failed to load Whisper model
'openai/whisper-base.en': <reason>`). Audio loading first tries `soundfile` and
falls back to `torchaudio` for formats the local `libsndfile` build can't
decode — if both fail, an `AudioLoadError` is raised with a hint about format
support. The CLI returns distinct non-zero exit codes for missing files (`2`),
audio decode failures (`3`), and other runtime errors (`4`).

---

## Known limitations

- **Per-segment ASR on very short clips.** The pipeline transcribes each VAD
  segment in isolation. On clips shorter than ~1 second Whisper has very
  little context to work with and can hallucinate or mis-segment a single word
  (visible on `jfk.flac` in the bundled sample output). For longer-form audio
  this isn't an issue. A future improvement is to transcribe the full waveform
  once with Whisper's own timestamping and align the chunks to VAD output.
- **Flan-T5-base on short transcripts.** Flan-T5-base produces low-quality
  summaries on transcripts under ~50 words because there isn't enough context
  for it to actually compress information. The
  `--min-summary-words` flag lets you skip summarization below a threshold
  (default `0` — always summarize). For better quality on short audio, switch
  to `--summarizer-model google/flan-t5-large`.
- **MP3 support depends on the local audio backend.** WAV and FLAC always
  work. MP3 needs either a recent `libsndfile` (1.1.0+) or `ffmpeg` on `PATH`
  for the `torchaudio` fallback.
- **No batch mode yet.** Single-file processing only; the `Bonus` batch-mode
  item from the spec is not implemented.

---

## Project layout

```
.
├── main.py                # CLI entry point
├── pipeline/
│   ├── __init__.py
│   ├── vad.py             # SileroVAD + AudioLoadError
│   ├── asr.py             # WhisperASR + Transcription
│   ├── summarizer.py      # FlanT5Summarizer + StructuredSummary
│   └── pipeline.py        # SpeechPipeline + PipelineResult
├── tests/
│   └── test_pipeline.py   # 14 unit + integration tests
├── requirements.txt
├── result.json            # sample output from jfk.flac
└── jfk.flac               # sample input
```
