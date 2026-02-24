"""Main pipeline: video -> frames -> OCR -> dedup -> SRT."""

from __future__ import annotations

from pathlib import Path

import cv2
from tqdm import tqdm

from srt_extractor.dedup import SubtitleSegment, deduplicate
from srt_extractor.ocr import OCREngine, create_ocr_engine
from srt_extractor.preprocessor import crop_subtitle_region, is_blank_frame
from srt_extractor.srt_writer import write_srt


def extract_subtitles(
    video_path: str | Path,
    output_path: str | Path,
    fps: float = 2.0,
    crop_top: float = 0.80,
    crop_bottom: float = 1.0,
    confidence_threshold: float = 0.7,
    similarity_threshold: float = 0.85,
    ocr_engine_name: str = "rapidocr",
    verbose: bool = False,
    skip_start: float = 0.0,
    skip_end: float = 0.0,
) -> list[SubtitleSegment]:
    """Extract burned-in subtitles from a video file.

    Args:
        video_path: Path to the input video file.
        output_path: Path to write the output SRT file.
        fps: Frames per second to sample (default 2).
        crop_top: Top of subtitle region as fraction of frame height.
        crop_bottom: Bottom of subtitle region as fraction of frame height.
        confidence_threshold: Minimum OCR confidence to accept a result.
        similarity_threshold: Threshold for deduplicating consecutive texts.
        ocr_engine_name: Name of OCR engine to use.
        verbose: Print extra debug info.
        skip_start: Seconds to skip from the beginning of the video.
        skip_end: Seconds to skip from the end of the video.

    Returns:
        List of extracted subtitle segments.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0
    frame_interval = int(video_fps / fps) if fps > 0 else 1

    if verbose:
        print(f"Video: {video_path.name}")
        print(f"  FPS: {video_fps:.1f}, Duration: {duration:.1f}s, Total frames: {total_frames}")
        print(f"  Sampling every {frame_interval} frames ({fps} fps)")
        print(f"  Crop region: {crop_top:.0%} - {crop_bottom:.0%} of frame height")

    print(f"Initializing {ocr_engine_name} OCR engine...")
    engine: OCREngine = create_ocr_engine(ocr_engine_name)

    ocr_results: list[tuple[float, str]] = []
    # Calculate start and end frames to skip
    start_frame = int(skip_start * video_fps)
    end_frame = int(total_frames - skip_end * video_fps)

    frame_num = 0
    sampled = 0
    blanks = 0

    estimated_samples = (end_frame - start_frame) // frame_interval if frame_interval > 0 else (end_frame - start_frame)
    pbar = tqdm(total=estimated_samples, desc="Extracting", unit="frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num < start_frame:
            frame_num += 1
            continue
        if frame_num >= end_frame:
            break

        if frame_num % frame_interval != 0:
            frame_num += 1
            continue

        timestamp = frame_num / video_fps
        cropped = crop_subtitle_region(frame, crop_top, crop_bottom)

        if is_blank_frame(cropped):
            blanks += 1
            frame_num += 1
            sampled += 1
            pbar.update(1)
            continue

        text, confidence = engine.recognize(cropped)

        if text.strip() and confidence >= confidence_threshold:
            ocr_results.append((timestamp, text.strip()))
            if verbose:
                print(f"  [{timestamp:.1f}s] ({confidence:.2f}) {text.strip()}")

        frame_num += 1
        sampled += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    print(f"Sampled {sampled} frames, {blanks} blank, {len(ocr_results)} with text")

    segments = deduplicate(ocr_results, similarity_threshold)
    print(f"Deduplicated to {len(segments)} subtitle segments")

    write_srt(segments, output_path)
    print(f"Written to {output_path}")

    return segments
