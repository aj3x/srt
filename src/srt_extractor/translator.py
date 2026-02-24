"""Translation engines for Chinese-to-English subtitle translation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import srt as srt_lib


class TranslationEngine(ABC):
    """Abstract base class for translation engines."""

    @abstractmethod
    def translate_batch(self, texts: list[str]) -> list[str]:
        """Translate a batch of Chinese texts to English."""


class GoogleTranslationEngine(TranslationEngine):
    """Online translation using Google Translate via deep-translator."""

    def translate_batch(self, texts: list[str]) -> list[str]:
        from deep_translator import GoogleTranslator

        translator = GoogleTranslator(source="zh-CN", target="en")
        results = []
        for text in texts:
            try:
                results.append(translator.translate(text))
            except Exception as e:
                results.append(f"[Translation error: {e}]")
        return results


class ArgosTranslationEngine(TranslationEngine):
    """Offline translation using Argos Translate."""

    def __init__(self) -> None:
        import argostranslate.package
        import argostranslate.translate

        # Ensure the zh->en package is installed
        available = argostranslate.package.get_available_packages()
        pkg = next(
            (p for p in available if p.from_code == "zh" and p.to_code == "en"),
            None,
        )
        if pkg is None:
            raise RuntimeError(
                "Argos zh->en package not available. "
                "Run: argospm install translate-zh_en"
            )

        installed_codes = {
            (p.from_code, p.to_code)
            for p in argostranslate.translate.get_installed_languages()
            for p in []  # placeholder
        }
        # Check if already installed by trying to translate
        try:
            argostranslate.translate.translate("测试", "zh", "en")
        except Exception:
            pkg.install()

        self._translate = argostranslate.translate.translate

    def translate_batch(self, texts: list[str]) -> list[str]:
        import argostranslate.translate

        results = []
        for text in texts:
            try:
                results.append(argostranslate.translate.translate(text, "zh", "en"))
            except Exception as e:
                results.append(f"[Translation error: {e}]")
        return results


def create_translation_engine(engine_name: str = "google") -> TranslationEngine:
    """Factory function to create a translation engine by name."""
    engines = {
        "google": GoogleTranslationEngine,
        "argos": ArgosTranslationEngine,
    }
    if engine_name not in engines:
        raise ValueError(f"Unknown translation engine: {engine_name!r}. Choose from: {list(engines)}")
    return engines[engine_name]()


def translate_srt(
    subtitles: list[srt_lib.Subtitle],
    engine: TranslationEngine,
    batch_size: int = 20,
) -> list[srt_lib.Subtitle]:
    """Translate a list of SRT subtitles.

    Args:
        subtitles: Parsed SRT subtitle objects.
        engine: Translation engine to use.
        batch_size: Number of subtitles to translate per batch.

    Returns:
        New list of subtitles with translated content.
    """
    from tqdm import tqdm

    translated = []
    for i in tqdm(range(0, len(subtitles), batch_size), desc="Translating"):
        batch = subtitles[i : i + batch_size]
        texts = [sub.content for sub in batch]
        translations = engine.translate_batch(texts)
        for sub, trans in zip(batch, translations):
            translated.append(srt_lib.Subtitle(
                index=sub.index,
                start=sub.start,
                end=sub.end,
                content=trans,
            ))
    return translated
