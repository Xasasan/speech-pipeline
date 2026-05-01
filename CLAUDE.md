# BB — Speech Processing Pipeline

## What this project does
Takes audio file → VAD → ASR → Summarizer → outputs JSON

## Stack
- VAD: Silero VAD, threshold=0.7
- ASR: OpenAI Whisper, whisper-base.en
- Summarizer: Flan-T5-base
- Audio format: 16000 Hz, float32

## File structure
- pipeline/vad.py → SileroVAD
- pipeline/asr.py → WhisperASR
- pipeline/summarizer.py → FlanT5Summarizer
- pipeline/pipeline.py → SpeechPipeline
- main.py → CLI entry point

## How to run
python main.py jfk.flac --verbose

## Known problems
- Flan-T5-base is too weak for short audio
- Skip summarizer if transcript under 100 words

## Rules
- All audio tensors must be float32
- Sample rate always 16000 Hz
- Never commit directly to main