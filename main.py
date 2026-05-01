import argparse
import json
import logging
import sys
from pathlib import Path

from pipeline import FlanT5Summarizer, SileroVAD, SpeechPipeline, WhisperASR
from pipeline.vad import AudioLoadError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end speech pipeline: VAD -> ASR -> structured summary."
    )
    parser.add_argument(
        "audio",
        type=str,
        nargs="?",
        default=None,
        help="Path to input audio file (wav/mp3/flac/...). May also be passed via --input.",
    )
    parser.add_argument(
        "--input", "-i", type=str, default=None, dest="input_flag",
        help="Path to input audio file (alternative to positional argument).",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None, help="Write result JSON to this path."
    )
    parser.add_argument(
        "--asr-model", type=str, default="openai/whisper-base.en", help="HF ASR model id."
    )
    parser.add_argument(
        "--summarizer-model",
        type=str,
        default="google/flan-t5-base",
        help="HF T5-family model id for summarization.",
    )
    parser.add_argument(
        "--vad-threshold", type=float, default=0.7, help="Silero VAD speech probability threshold."
    )
    parser.add_argument(
        "--min-summary-words",
        type=int,
        default=0,
        help="Skip summarization if the transcript has fewer than this many words (0 = always summarize).",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    audio_path = args.audio or args.input_flag
    if not audio_path:
        parser.error("an audio path is required (positional or --input)")
    args.audio = audio_path
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        pipeline = SpeechPipeline(
            vad=SileroVAD(threshold=args.vad_threshold),
            asr=WhisperASR(model_name=args.asr_model),
            summarizer=FlanT5Summarizer(model_name=args.summarizer_model),
            min_words_for_summary=args.min_summary_words,
        )
        result = pipeline.run(args.audio)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except AudioLoadError as e:
        print(f"Error: could not decode audio. {e}", file=sys.stderr)
        return 3
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 4

    payload = result.to_dict()
    output_json = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        print(f"Wrote result to {args.output}")
    else:
        print(output_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
