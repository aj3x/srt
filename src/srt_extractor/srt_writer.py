"""SRT file read/write using the srt library."""

from __future__ import annotations

import datetime
from pathlib import Path

import srt

from srt_extractor.dedup import SubtitleSegment


def segments_to_srt(segments: list[SubtitleSegment]) -> str:
    """Convert subtitle segments to SRT formatted string."""
    subs = []
    for i, seg in enumerate(segments, start=1):
        subs.append(srt.Subtitle(
            index=i,
            start=datetime.timedelta(seconds=seg.start_time),
            end=datetime.timedelta(seconds=seg.end_time),
            content=seg.text,
        ))
    return srt.compose(subs)


def write_srt(segments: list[SubtitleSegment], output_path: str | Path) -> None:
    """Write subtitle segments to an SRT file."""
    content = segments_to_srt(segments)
    Path(output_path).write_text(content, encoding="utf-8")


def read_srt(path: str | Path) -> list[srt.Subtitle]:
    """Read and parse an SRT file."""
    text = Path(path).read_text(encoding="utf-8")
    return list(srt.parse(text))


def write_srt_subtitles(subtitles: list[srt.Subtitle], output_path: str | Path) -> None:
    """Write srt.Subtitle objects to a file."""
    content = srt.compose(subtitles)
    Path(output_path).write_text(content, encoding="utf-8")
