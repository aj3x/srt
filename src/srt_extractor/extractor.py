"""Main pipeline: video -> frames -> OCR -> track -> SRT."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
from tqdm import tqdm

from srt_extractor.dedup import SubtitleSegment
from srt_extractor.ocr import OCREngine, create_ocr_engine
from srt_extractor.preprocessor import crop_subtitle_region, is_blank_frame
from srt_extractor.srt_writer import write_srt
from srt_extractor.tracker import TextTracker

# Matches at least one CJK ideograph, Hangul, Kana, or Latin letter.
_HAS_WORD_CHAR = re.compile(
    r"[\u4e00-\u9fff"    # CJK Unified Ideographs
    r"\u3400-\u4dbf"     # CJK Extension A
    r"\u3040-\u309f"     # Hiragana
    r"\u30a0-\u30ff"     # Katakana
    r"\uac00-\ud7af"     # Hangul
    r"a-zA-Z]",          # Latin
)


def _is_ocr_noise(text: str) -> bool:
    """Return True if *text* looks like OCR noise rather than real content."""
    # Too short to be meaningful
    # if len(text) < 2:
    #     return True

    # No real word characters (only punctuation / symbols / digits)
    if not _HAS_WORD_CHAR.search(text):
        return True

    # Every non-space character is the same (e.g. "||||", "----", "AAAA")
    unique = set(text.replace(" ", ""))
    if len(unique) == 1:
        return True

    # Pure digits / whitespace (timecodes, frame counters)
    if text.replace(" ", "").isdigit():
        return True

    # Unreasonably long for a subtitle line
    if len(text) > 200:
        return True
    
    # temporary for chinese
    if re.search(r"[a-zA-Z]", text):
        return True

    return False


def extract_subtitles(
    video_path: str | Path,
    output_path: str | Path,
    fps: float = 2.0,
    crop_top: float = 0.80,
    crop_bottom: float = 1.0,
    confidence_threshold: float = 0.7,
    similarity_threshold: float = 0.50,
    ocr_engine_name: str = "rapidocr",
    verbose: bool = False,
    skip_start: float = 0.0,
    skip_end: float = 0.0,
    extend_start: float = 0.5,
    extend_end: float = 0.5,
    max_cps: float = 20.0,
) -> list[SubtitleSegment]:
    """Extract burned-in subtitles from a video file.

    Each text detection is tracked across frames by bounding-box overlap.
    Text that stays in the same position becomes a single SRT entry.  When
    it disappears, the entry is finalized.  Multiple simultaneous text
    regions (subtitles + on-screen signs) are tracked independently and
    interleaved in the output SRT ordered by start time.

    Args:
        video_path: Path to the input video file.
        output_path: Path to write the output SRT file.
        fps: Frames per second to sample (default 2).
        crop_top: Top of subtitle region as fraction of frame height.
        crop_bottom: Bottom of subtitle region as fraction of frame height.
        confidence_threshold: Minimum OCR confidence to accept a result.
        similarity_threshold: Threshold for matching text across frames.
        ocr_engine_name: Name of OCR engine to use.
        verbose: Print extra debug info.
        skip_start: Seconds to skip from the beginning of the video.
        skip_end: Seconds to skip from the end of the video.
        extend_start: Fraction of sampling interval to pad before segment start.
        extend_end: Fraction of sampling interval to pad after segment end.
        max_cps: Maximum characters per second; segments above this are dropped.

    Returns:
        List of extracted subtitle segments sorted by start time.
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

    tracker = TextTracker(
        text_similarity_threshold=similarity_threshold,
    )

    start_frame = int(skip_start * video_fps)
    end_frame = int(total_frames - skip_end * video_fps)

    frame_num = 0
    sampled = 0
    blanks = 0
    detection_count = 0

    estimated_samples = (end_frame - start_frame) // frame_interval if frame_interval > 0 else (end_frame - start_frame)
    pbar = tqdm(total=estimated_samples, desc="Extracting", unit="frame")

    crop_height_frac = crop_bottom - crop_top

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
            # Still update tracker with empty detections so missing-frame
            # counting works correctly.
            tracker.update(timestamp, [])
            blanks += 1
            frame_num += 1
            sampled += 1
            pbar.update(1)
            continue

        raw_detections = engine.recognize_detailed(cropped)

        # Filter by confidence / noise and remap bboxes from crop-relative
        # to full-frame-relative coordinates.
        filtered = []
        for det in raw_detections:
            text = det.text.strip()
            if text and det.confidence >= confidence_threshold and not _is_ocr_noise(text):
                x_min, y_min, x_max, y_max = det.bbox
                det.bbox = (
                    x_min,
                    crop_top + y_min * crop_height_frac,
                    x_max,
                    crop_top + y_max * crop_height_frac,
                )
                det.text = det.text.strip()
                filtered.append(det)
                detection_count += 1
                if verbose:
                    print(f"  [{timestamp:.1f}s] ({det.confidence:.2f}) {det.text}")

        tracker.update(timestamp, filtered)

        frame_num += 1
        sampled += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    print(f"Sampled {sampled} frames, {blanks} blank, {detection_count} detections with text")

    segments = tracker.finalize()
    print(f"Tracked to {len(segments)} subtitle segments")

    # Filter out segments with unreasonably high characters-per-second.
    before_count = len(segments)
    segments = [
        seg for seg in segments
        if seg.end_time > seg.start_time
        and len(seg.text) / (seg.end_time - seg.start_time) <= max_cps
    ]
    filtered_count = before_count - len(segments)

    # Pad segment timing to compensate for discrete sampling.
    sample_interval_sec = frame_interval / video_fps
    for seg in segments:
        seg.start_time = max(seg.start_time - extend_start * sample_interval_sec, 0)
        seg.end_time += extend_end * sample_interval_sec

    if filtered_count:
        print(f"Filtered {filtered_count} segment(s) exceeding {max_cps} CPS")

    write_srt(segments, output_path)
    print(f"Written to {output_path}")

    return segments
