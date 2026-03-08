"""Frame cropping and blank detection for subtitle extraction."""

from __future__ import annotations

import numpy as np


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale frame to uint8 grayscale."""
    if frame.ndim == 3:
        return np.mean(frame, axis=2).astype(np.uint8)
    return frame


def crop_subtitle_region(
    frame: np.ndarray,
    crop_top: float = 0.80,
    crop_bottom: float = 1.0,
) -> np.ndarray:
    """Crop the subtitle region from a video frame.

    Args:
        frame: BGR image array (H, W, C).
        crop_top: Fraction from top where subtitle region starts (0.0-1.0).
        crop_bottom: Fraction from top where subtitle region ends (0.0-1.0).

    Returns:
        Cropped frame containing the subtitle region.
    """
    h = frame.shape[0]
    y_start = int(h * crop_top)
    y_end = int(h * crop_bottom)
    return frame[y_start:y_end, :]


def is_blank_frame(
    frame: np.ndarray,
    pixel_threshold: int = 30,
    ratio_threshold: float = 0.01,
) -> bool:
    """Detect whether a cropped subtitle region is blank (no text).

    Uses a fast check: converts to grayscale and counts pixels that are
    bright enough to be text against a dark background, or dark enough
    to be text against a light background.

    Args:
        frame: Cropped BGR image of the subtitle region.
        pixel_threshold: Minimum brightness difference from the median
            to consider a pixel as potential text.
        ratio_threshold: Minimum fraction of non-background pixels
            required to consider the frame non-blank.

    Returns:
        True if the frame appears blank (no subtitle text).
    """
    if frame.size == 0:
        return True

    gray = _to_gray(frame)
    median = np.median(gray)
    diff = np.abs(gray.astype(np.int16) - int(median))
    text_pixels = np.count_nonzero(diff > pixel_threshold)
    ratio = text_pixels / gray.size
    return ratio < ratio_threshold
