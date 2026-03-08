"""CLI interface for srt-extractor with three subcommands."""

from __future__ import annotations

import argparse
import sys
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from srt_extractor import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="srt-extractor",
        description="Extract burned-in Chinese subtitles from video files using OCR",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- extract ---
    extract_parser = subparsers.add_parser("extract", help="Extract Chinese subtitles from video")
    extract_parser.add_argument("video", help="Path to the input video file")
    extract_parser.add_argument("-o", "--output", required=True, help="Output SRT file path")
    extract_parser.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate (default: 2)")
    extract_parser.add_argument("--crop-top", type=float, default=0.80, help="Top of subtitle region (0.0-1.0, default: 0.80)")
    extract_parser.add_argument("--crop-bottom", type=float, default=1.0, help="Bottom of subtitle region (0.0-1.0, default: 1.0)")
    extract_parser.add_argument("--confidence", type=float, default=0.3, help="Minimum OCR confidence (default: 0.3)")
    extract_parser.add_argument("--similarity", type=float, default=0.50, help="Text similarity threshold for tracking across frames (default: 0.50)")
    extract_parser.add_argument("--ocr-engine", choices=["rapidocr", "easyocr", "ocrmac"], default="rapidocr", help="OCR engine (default: rapidocr)")
    extract_parser.add_argument("--skip-start", type=float, default=0.0, help="Seconds to skip from start of video (default: 0)")
    extract_parser.add_argument("--skip-end", type=float, default=0.0, help="Seconds to skip from end of video (default: 0)")
    extract_parser.add_argument("--extend-start", type=float, default=0.5, help="Fraction of sampling interval to pad before segment start (default: 0.5)")
    extract_parser.add_argument("--extend-end", type=float, default=0.5, help="Fraction of sampling interval to pad after segment end (default: 0.5)")
    extract_parser.add_argument("--max-cps", type=float, default=20.0, help="Maximum characters per second; segments above this are dropped (default: 20)")

    # --- translate ---
    translate_parser = subparsers.add_parser("translate", help="Translate an existing SRT file to English")
    translate_parser.add_argument("srt_file", help="Path to the input Chinese SRT file")
    translate_parser.add_argument("-o", "--output", required=True, help="Output translated SRT file path")
    translate_parser.add_argument("--engine", choices=["google", "argos", "llm", "claude"], default="google", help="Translation engine (default: google)")
    translate_parser.add_argument("--batch-size", type=int, default=20, help="Translation batch size (default: 20)")
    translate_parser.add_argument("--model", help="LLM model name (e.g. gpt-4o-mini, deepseek-chat, claude-sonnet-4-6)")
    translate_parser.add_argument("--base-url", help="API base URL for OpenAI-compatible engines (e.g. https://api.deepseek.com)")
    translate_parser.add_argument("--context-lines", type=int, default=10, help="Number of preceding subtitles to include as context for LLM engines (default: 10)")

    # --- full ---
    full_parser = subparsers.add_parser("full", help="Extract subtitles and translate in one step")
    full_parser.add_argument("video", help="Path to the input video file")
    full_parser.add_argument("-o", "--output", required=True, help="Output translated SRT file path")
    full_parser.add_argument("--chinese-srt", help="Also save Chinese SRT to this path")
    full_parser.add_argument("--fps", type=float, default=2.0, help="Frame sampling rate (default: 2)")
    full_parser.add_argument("--crop-top", type=float, default=0.80, help="Top of subtitle region (0.0-1.0, default: 0.80)")
    full_parser.add_argument("--crop-bottom", type=float, default=1.0, help="Bottom of subtitle region (0.0-1.0, default: 1.0)")
    full_parser.add_argument("--confidence", type=float, default=0.3, help="Minimum OCR confidence (default: 0.3)")
    full_parser.add_argument("--similarity", type=float, default=0.50, help="Text similarity threshold for tracking across frames (default: 0.50)")
    full_parser.add_argument("--ocr-engine", choices=["rapidocr", "easyocr", "ocrmac"], default="rapidocr", help="OCR engine (default: rapidocr)")
    full_parser.add_argument("--skip-start", type=float, default=0.0, help="Seconds to skip from start of video (default: 0)")
    full_parser.add_argument("--skip-end", type=float, default=0.0, help="Seconds to skip from end of video (default: 0)")
    full_parser.add_argument("--extend-start", type=float, default=0.5, help="Fraction of sampling interval to pad before segment start (default: 0.5)")
    full_parser.add_argument("--extend-end", type=float, default=0.5, help="Fraction of sampling interval to pad after segment end (default: 0.5)")
    full_parser.add_argument("--max-cps", type=float, default=20.0, help="Maximum characters per second; segments above this are dropped (default: 20)")
    full_parser.add_argument("--engine", choices=["google", "argos", "llm", "claude"], default="google", help="Translation engine (default: google)")
    full_parser.add_argument("--batch-size", type=int, default=20, help="Translation batch size (default: 20)")
    full_parser.add_argument("--model", help="LLM model name (e.g. gpt-4o-mini, deepseek-chat, claude-sonnet-4-6)")
    full_parser.add_argument("--base-url", help="API base URL for OpenAI-compatible engines (e.g. https://api.deepseek.com)")
    full_parser.add_argument("--context-lines", type=int, default=10, help="Number of preceding subtitles to include as context for LLM engines (default: 10)")

    return parser


def cmd_extract(args: argparse.Namespace) -> None:
    from srt_extractor.extractor import extract_subtitles

    extract_subtitles(
        video_path=args.video,
        output_path=args.output,
        fps=args.fps,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        confidence_threshold=args.confidence,
        similarity_threshold=args.similarity,
        ocr_engine_name=args.ocr_engine,
        verbose=args.verbose,
        skip_start=args.skip_start,
        skip_end=args.skip_end,
        extend_start=args.extend_start,
        extend_end=args.extend_end,
        max_cps=args.max_cps,
    )


def cmd_translate(args: argparse.Namespace) -> None:
    from srt_extractor.srt_writer import read_srt, write_srt_subtitles
    from srt_extractor.translator import create_translation_engine, translate_srt

    print(f"Reading {args.srt_file}...")
    subtitles = read_srt(args.srt_file)
    print(f"Loaded {len(subtitles)} subtitles")

    engine_kwargs = {}
    if args.model:
        engine_kwargs["model"] = args.model
    if args.base_url:
        engine_kwargs["base_url"] = args.base_url

    print(f"Translating with {args.engine} engine...")
    engine = create_translation_engine(args.engine, **engine_kwargs)
    translated = translate_srt(subtitles, engine, batch_size=args.batch_size, context_lines=args.context_lines)

    write_srt_subtitles(translated, args.output)
    print(f"Written to {args.output}")


def cmd_full(args: argparse.Namespace) -> None:
    import tempfile
    from pathlib import Path

    from srt_extractor.extractor import extract_subtitles
    from srt_extractor.srt_writer import read_srt, write_srt_subtitles
    from srt_extractor.translator import create_translation_engine, translate_srt

    # Determine where to save the Chinese SRT
    if args.chinese_srt:
        chinese_srt_path = args.chinese_srt
    else:
        chinese_srt_path = tempfile.mktemp(suffix=".srt")

    # Step 1: Extract
    segments = extract_subtitles(
        video_path=args.video,
        output_path=chinese_srt_path,
        fps=args.fps,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
        confidence_threshold=args.confidence,
        similarity_threshold=args.similarity,
        ocr_engine_name=args.ocr_engine,
        verbose=args.verbose,
        skip_start=args.skip_start,
        skip_end=args.skip_end,
        extend_start=args.extend_start,
        extend_end=args.extend_end,
        max_cps=args.max_cps,
    )

    # Step 2: Translate
    subtitles = read_srt(chinese_srt_path)
    if not subtitles:
        print("No subtitles extracted — nothing to translate.")
        return

    engine_kwargs = {}
    if args.model:
        engine_kwargs["model"] = args.model
    if args.base_url:
        engine_kwargs["base_url"] = args.base_url

    print(f"\nTranslating {len(subtitles)} subtitles with {args.engine} engine...")
    engine = create_translation_engine(args.engine, **engine_kwargs)
    translated = translate_srt(subtitles, engine, batch_size=args.batch_size, context_lines=args.context_lines)

    write_srt_subtitles(translated, args.output)
    print(f"Translated SRT written to {args.output}")

    # Clean up temp file if we created one
    if not args.chinese_srt:
        Path(chinese_srt_path).unlink(missing_ok=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    commands = {
        "extract": cmd_extract,
        "translate": cmd_translate,
        "full": cmd_full,
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
