"""Track text detections across video frames by bounding-box overlap."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from srt_extractor.dedup import SubtitleSegment
from srt_extractor.ocr import OCRDetection


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two (x_min, y_min, x_max, y_max) boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _text_similarity(a: str, b: str) -> float:
    """Similarity based on matching characters relative to the longer string.

    Using ``max(len(a), len(b))`` as the denominator prevents short strings
    from scoring high simply because they are a prefix/subset of a longer
    string (e.g. "这么" vs "这么可爱对吧" → 2/6 ≈ 0.33, not 0.50).
    """
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b)
    matching = sum(block.size for block in sm.get_matching_blocks())
    return matching / max(len(a), len(b))


@dataclass
class _Track:
    """An active text region being tracked across frames."""

    text: str
    best_confidence: float
    bbox: tuple[float, float, float, float]
    start_time: float
    end_time: float
    last_seen_step: int
    hit_count: int = 1


@dataclass
class TextTracker:
    """Tracks text detections across frames using bounding-box IoU.

    For each frame, detections are matched to active tracks by spatial
    overlap (IoU).  If the text is similar, the track is extended.  If the
    text changed at the same position (e.g. a new subtitle replacing the
    old one), the old track is finalized and a new one starts.  Tracks
    that haven't been seen for ``max_missing`` sampling steps are finalized
    automatically.

    After all frames are processed, call ``finalize()`` to collect every
    track as a ``SubtitleSegment`` sorted by start time.
    """

    iou_threshold: float = 0.20
    text_similarity_threshold: float = 0.50
    max_missing: int = 3
    _active: list[_Track] = field(default_factory=list, init=False)
    _finalized: list[_Track] = field(default_factory=list, init=False)
    _step: int = field(default=0, init=False)

    def update(self, timestamp: float, detections: list[OCRDetection]) -> None:
        """Process one frame's worth of detections."""
        matched_track_idxs: set[int] = set()
        matched_det_idxs: set[int] = set()

        # Build (det_idx, track_idx, iou) pairs sorted best-first
        pairs: list[tuple[int, int, float]] = []
        for di, det in enumerate(detections):
            for ti, track in enumerate(self._active):
                score = _iou(det.bbox, track.bbox)
                if score >= self.iou_threshold:
                    pairs.append((di, ti, score))
        pairs.sort(key=lambda x: x[2], reverse=True)

        # Greedy assignment
        for di, ti, _score in pairs:
            if di in matched_det_idxs or ti in matched_track_idxs:
                continue

            det = detections[di]
            track = self._active[ti]

            if _text_similarity(det.text, track.text) >= self.text_similarity_threshold:
                # Same text still on screen — extend the track
                track.end_time = timestamp
                track.last_seen_step = self._step
                track.hit_count += 1
                # Keep the highest-confidence version of the text
                if det.confidence > track.best_confidence:
                    track.text = det.text
                    track.best_confidence = det.confidence
                    track.bbox = det.bbox
            else:
                # Different text at the same position — finalize old, start new
                self._finalized.append(track)
                self._active[ti] = _Track(
                    text=det.text,
                    best_confidence=det.confidence,
                    bbox=det.bbox,
                    start_time=timestamp,
                    end_time=timestamp,
                    last_seen_step=self._step,
                )

            matched_track_idxs.add(ti)
            matched_det_idxs.add(di)

        # Unmatched detections → new tracks
        for di, det in enumerate(detections):
            if di not in matched_det_idxs:
                self._active.append(_Track(
                    text=det.text,
                    best_confidence=det.confidence,
                    bbox=det.bbox,
                    start_time=timestamp,
                    end_time=timestamp,
                    last_seen_step=self._step,
                ))

        # Finalize tracks that have been missing too long
        still_active: list[_Track] = []
        for ti, track in enumerate(self._active):
            if ti in matched_track_idxs:
                still_active.append(track)
            elif self._step - track.last_seen_step >= self.max_missing:
                self._finalized.append(track)
            else:
                still_active.append(track)
        self._active = still_active

        self._step += 1

    def finalize(self) -> list[SubtitleSegment]:
        """Flush all remaining tracks and return segments sorted by time."""
        self._finalized.extend(self._active)
        self._active.clear()

        segments = [
            SubtitleSegment(
                text=t.text.strip(),
                start_time=t.start_time,
                end_time=t.end_time,
            )
            for t in self._finalized
            if t.text.strip()
        ]
        segments.sort(key=lambda s: s.start_time)
        return segments
