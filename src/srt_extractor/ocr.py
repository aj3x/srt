"""OCR engine abstraction for subtitle text recognition."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class OCRDetection:
    """A single OCR detection with position information."""

    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max) normalized 0-1


def _corners_to_bbox(
    corners: np.ndarray, frame_width: int, frame_height: int,
) -> tuple[float, float, float, float]:
    """Convert corner points to normalized (x_min, y_min, x_max, y_max)."""
    pts = np.array(corners)
    x_min = float(pts[:, 0].min()) / frame_width
    y_min = float(pts[:, 1].min()) / frame_height
    x_max = float(pts[:, 0].max()) / frame_width
    y_max = float(pts[:, 1].max()) / frame_height
    return (x_min, y_min, x_max, y_max)


class OCREngine(ABC):
    """Abstract base class for OCR engines."""

    @abstractmethod
    def recognize(self, frame: np.ndarray) -> tuple[str, float]:
        """Run OCR on a cropped subtitle frame.

        Args:
            frame: BGR image array of the subtitle region.

        Returns:
            (recognized_text, confidence) where confidence is 0.0-1.0.
        """

    @abstractmethod
    def recognize_detailed(self, frame: np.ndarray) -> list[OCRDetection]:
        """Run OCR and return individual detections with bounding boxes.

        Args:
            frame: BGR image array of the subtitle region.

        Returns:
            List of OCRDetection with text, confidence, and normalized bbox.
        """


class RapidOCREngine(OCREngine):
    """OCR engine using RapidOCR (ONNX-based PaddleOCR models).

    Uses lowered internal thresholds so that filtering is controlled by the
    caller's confidence_threshold rather than being silently discarded inside
    the OCR engine.
    """

    def __init__(self) -> None:
        from rapidocr import RapidOCR
        self._engine = RapidOCR(params={
            "Global.text_score": 0.2,
            "Det.box_thresh": 0.3,
        })

    def recognize(self, frame: np.ndarray) -> tuple[str, float]:
        result = self._engine(frame)

        if not result.txts:
            return "", 0.0

        text = " ".join(result.txts)
        avg_confidence = sum(result.scores) / len(result.scores)
        return text, avg_confidence

    def recognize_detailed(self, frame: np.ndarray) -> list[OCRDetection]:
        result = self._engine(frame)

        if not result.txts:
            return []

        h, w = frame.shape[:2]
        detections = []
        for txt, score, box in zip(result.txts, result.scores, result.boxes):
            bbox = _corners_to_bbox(box, w, h)
            detections.append(OCRDetection(text=txt, confidence=score, bbox=bbox))
        return detections


class EasyOCREngine(OCREngine):
    """OCR engine using EasyOCR (PyTorch-based)."""

    def __init__(self) -> None:
        import easyocr
        self._reader = easyocr.Reader(["ch_sim", "en"], gpu=False)

    def recognize(self, frame: np.ndarray) -> tuple[str, float]:
        results = self._reader.readtext(frame)

        if not results:
            return "", 0.0

        texts = []
        confidences = []
        for _bbox, text, conf in results:
            texts.append(text)
            confidences.append(conf)

        combined_text = " ".join(texts)
        avg_confidence = sum(confidences) / len(confidences)
        return combined_text, avg_confidence

    def recognize_detailed(self, frame: np.ndarray) -> list[OCRDetection]:
        results = self._reader.readtext(frame)

        if not results:
            return []

        h, w = frame.shape[:2]
        detections = []
        for corners, text, conf in results:
            bbox = _corners_to_bbox(corners, w, h)
            detections.append(OCRDetection(text=text, confidence=conf, bbox=bbox))
        return detections


class OCRMacEngine(OCREngine):
    """OCR engine using Apple's Vision framework via ocrmac (macOS only)."""

    def __init__(self) -> None:
        from ocrmac.ocrmac import OCR as _OCR
        self._OCR = _OCR

    def _frame_to_pil(self, frame: np.ndarray):
        """Convert a BGR numpy array to a PIL RGB Image."""
        import cv2
        from PIL import Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @staticmethod
    def _apple_bbox_to_ours(
        x: float, y: float, w: float, h: float,
    ) -> tuple[float, float, float, float]:
        """Convert Apple Vision bbox (bottom-left origin) to (x_min, y_min, x_max, y_max) top-left origin."""
        return (x, 1.0 - y - h, x + w, 1.0 - y)

    def recognize(self, frame: np.ndarray) -> tuple[str, float]:
        pil_img = self._frame_to_pil(frame)
        results = self._OCR(
            pil_img,
            language_preference=["zh-Hans", "en-US"],
        ).recognize()

        if not results:
            return "", 0.0

        texts = [r[0] for r in results]
        confidences = [r[1] for r in results]
        return " ".join(texts), sum(confidences) / len(confidences)

    def recognize_detailed(self, frame: np.ndarray) -> list[OCRDetection]:
        pil_img = self._frame_to_pil(frame)
        results = self._OCR(
            pil_img,
            language_preference=["zh-Hans", "en-US"],
        ).recognize()

        if not results:
            return []

        detections = []
        for text, confidence, apple_bbox in results:
            bbox = self._apple_bbox_to_ours(*apple_bbox)
            detections.append(OCRDetection(text=text, confidence=confidence, bbox=bbox))
        return detections


def create_ocr_engine(engine_name: str = "rapidocr") -> OCREngine:
    """Factory function to create an OCR engine by name.

    Args:
        engine_name: One of "rapidocr", "easyocr", or "ocrmac".

    Returns:
        An initialized OCREngine instance.
    """
    engines = {
        "rapidocr": RapidOCREngine,
        "easyocr": EasyOCREngine,
        "ocrmac": OCRMacEngine,
    }
    if engine_name not in engines:
        raise ValueError(f"Unknown OCR engine: {engine_name!r}. Choose from: {list(engines)}")
    return engines[engine_name]()
