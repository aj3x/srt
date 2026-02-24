"""Deduplicate consecutive OCR results into subtitle segments."""

from __future__ import annotations

import difflib
from dataclasses import dataclass


@dataclass
class SubtitleSegment:
    """A deduplicated subtitle segment with timing."""

    text: str
    start_time: float  # seconds
    end_time: float    # seconds


def text_similarity(a: str, b: str) -> float:
    """Compute similarity ratio between two strings."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def deduplicate(
    ocr_results: list[tuple[float, str]],
    similarity_threshold: float = 0.85,
) -> list[SubtitleSegment]:
    """Merge consecutive similar OCR results into subtitle segments.

    Args:
        ocr_results: List of (timestamp_seconds, text) pairs, sorted by time.
        similarity_threshold: Minimum similarity ratio to consider two
            consecutive texts as the same subtitle.

    Returns:
        List of SubtitleSegment with merged timing.
    """
    if not ocr_results:
        return []

    segments: list[SubtitleSegment] = []
    current_text = ocr_results[0][1]
    start_time = ocr_results[0][0]
    end_time = ocr_results[0][0]

    for timestamp, text in ocr_results[1:]:
        if text_similarity(current_text, text) >= similarity_threshold:
            # Same subtitle, extend end time
            end_time = timestamp
        else:
            # New subtitle — save the current one
            if current_text.strip():
                segments.append(SubtitleSegment(
                    text=current_text.strip(),
                    start_time=start_time,
                    end_time=end_time,
                ))
            current_text = text
            start_time = timestamp
            end_time = timestamp

    # Don't forget the last segment
    if current_text.strip():
        segments.append(SubtitleSegment(
            text=current_text.strip(),
            start_time=start_time,
            end_time=end_time,
        ))

    return segments
