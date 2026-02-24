"""OCR engine abstraction for subtitle text recognition."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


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


class RapidOCREngine(OCREngine):
    """OCR engine using RapidOCR (ONNX-based PaddleOCR models)."""

    def __init__(self) -> None:
        from rapidocr import RapidOCR
        self._engine = RapidOCR()

    def recognize(self, frame: np.ndarray) -> tuple[str, float]:
        result = self._engine(frame)

        if not result.txts:
            return "", 0.0

        text = " ".join(result.txts)
        avg_confidence = sum(result.scores) / len(result.scores)
        return text, avg_confidence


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


def create_ocr_engine(engine_name: str = "rapidocr") -> OCREngine:
    """Factory function to create an OCR engine by name.

    Args:
        engine_name: One of "rapidocr" or "easyocr".

    Returns:
        An initialized OCREngine instance.
    """
    engines = {
        "rapidocr": RapidOCREngine,
        "easyocr": EasyOCREngine,
    }
    if engine_name not in engines:
        raise ValueError(f"Unknown OCR engine: {engine_name!r}. Choose from: {list(engines)}")
    return engines[engine_name]()
