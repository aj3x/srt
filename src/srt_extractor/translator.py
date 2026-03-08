"""Translation engines for Chinese-to-English subtitle translation."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod

import srt as srt_lib


class TranslationEngine(ABC):
    """Abstract base class for translation engines."""

    @abstractmethod
    def translate_batch(
        self,
        texts: list[str],
        context: list[tuple[str, str]] | None = None,
    ) -> list[str]:
        """Translate a batch of Chinese texts to English.

        Args:
            texts: Chinese texts to translate.
            context: Optional list of (chinese, english) pairs from preceding
                subtitles, used by LLM engines for better translation quality.
        """


class GoogleTranslationEngine(TranslationEngine):
    """Online translation using Google Translate via deep-translator."""

    def translate_batch(
        self,
        texts: list[str],
        context: list[tuple[str, str]] | None = None,
    ) -> list[str]:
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

    def translate_batch(
        self,
        texts: list[str],
        context: list[tuple[str, str]] | None = None,
    ) -> list[str]:
        import argostranslate.translate

        results = []
        for text in texts:
            try:
                results.append(argostranslate.translate.translate(text, "zh", "en"))
            except Exception as e:
                results.append(f"[Translation error: {e}]")
        return results


def _build_llm_prompt(
    texts: list[str],
    context: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build system + user messages for LLM-based subtitle translation.

    Returns a list of message dicts with 'role' and 'content' keys.
    """
    system = (
        "You are a professional subtitle translator specializing in Chinese to English translation. "
        "Translate each numbered Chinese subtitle line into natural, idiomatic English. "
        "Preserve the meaning and tone of the original dialogue. "
        "Output ONLY the translations, one per line, in the format: N|translation "
        "where N is the line number. Do not add explanations or notes."
    )

    user_parts = []

    if context:
        user_parts.append("For context, here are the preceding subtitle lines (Chinese → English):")
        for zh, en in context:
            # Join multi-line content with spaces to avoid parsing ambiguity
            zh_flat = zh.replace("\n", " ")
            en_flat = en.replace("\n", " ")
            user_parts.append(f"  {zh_flat} → {en_flat}")
        user_parts.append("")

    user_parts.append("Translate the following Chinese subtitle lines:")
    for i, text in enumerate(texts, 1):
        text_flat = text.replace("\n", " ")
        user_parts.append(f"{i}|{text_flat}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _parse_llm_response(response: str, expected_count: int) -> list[str]:
    """Parse LLM response in N|text format with fallback strategies.

    Args:
        response: Raw LLM response text.
        expected_count: Number of translations expected.

    Returns:
        List of translated strings, padded with error markers if needed.
    """
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]

    # Strategy 1: Strict N|text parsing
    parsed: dict[int, str] = {}
    for line in lines:
        match = re.match(r"^(\d+)\|(.+)$", line)
        if match:
            idx = int(match.group(1))
            parsed[idx] = match.group(2).strip()

    if len(parsed) == expected_count:
        return [parsed.get(i, "[Translation error: missing]") for i in range(1, expected_count + 1)]

    # Strategy 2: Fall back to line-splitting with prefix stripping
    # Strip common prefixes like "1. ", "1) ", "1: ", "1|"
    stripped = []
    for line in lines:
        cleaned = re.sub(r"^\d+[\.\)\|:\-]\s*", "", line).strip()
        if cleaned:
            stripped.append(cleaned)

    if len(stripped) == expected_count:
        return stripped

    # Strategy 3: Last resort — use what we have, pad with error markers
    results = stripped[:expected_count] if stripped else lines[:expected_count]
    while len(results) < expected_count:
        results.append("[Translation error: LLM response parsing failed]")
    return results


class LLMTranslationEngine(TranslationEngine):
    """Translation using OpenAI-compatible APIs (GPT, DeepSeek, Ollama, etc.)."""

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None) -> None:
        try:
            import openai
        except ImportError:
            raise ImportError(
                "The 'openai' package is required for the LLM engine. "
                "Install it with: pip install -e '.[llm]'"
            )

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is required for the LLM engine."
            )

        kwargs: dict = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url

        self._client = openai.OpenAI(**kwargs)
        self._model = model

        # Validate API key and model existence
        try:
            models_response = self._client.models.list()
        except Exception as e:
            raise ValueError(f"OPENAI_API_KEY appears invalid or not accepted by the API provider: {e}")

        # Check if the requested model exists
        available_models = []
        if hasattr(models_response, 'data'):
            available_models = [m.id for m in models_response.data]
        elif isinstance(models_response, list):
            available_models = [m.get('id') or m.get('model') for m in models_response]
        else:
            available_models = [str(models_response)]

        if self._model not in available_models:
            raise ValueError(
                f"Model '{self._model}' not found in available models: {available_models}\n"
                "Check the model name and provider documentation."
            )

    def translate_batch(
        self,
        texts: list[str],
        context: list[tuple[str, str]] | None = None,
    ) -> list[str]:
        messages = _build_llm_prompt(texts, context)
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0.3,
            )
            # Handle both string and object responses
            if isinstance(response, str):
                content = response
            elif hasattr(response, "choices") and response.choices:
                content = response.choices[0].message.content or ""
            else:
                content = str(response)
            return _parse_llm_response(content, len(texts))
        except Exception as e:
            return [f"[Translation error: {e}]"] * len(texts)


class ClaudeTranslationEngine(TranslationEngine):
    """Translation using the Anthropic Claude API."""

    def __init__(self, model: str = "claude-sonnet-4-6") -> None:
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required for the Claude engine. "
                "Install it with: pip install -e '.[claude]'"
            )

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is required for the Claude engine."
            )

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def translate_batch(
        self,
        texts: list[str],
        context: list[tuple[str, str]] | None = None,
    ) -> list[str]:
        messages = _build_llm_prompt(texts, context)
        system_msg = messages[0]["content"]
        user_msg = messages[1]["content"]
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=system_msg,
                messages=[{"role": "user", "content": user_msg}],
                temperature=0.3,
            )
            content = response.content[0].text if response.content else ""
            return _parse_llm_response(content, len(texts))
        except Exception as e:
            return [f"[Translation error: {e}]"] * len(texts)


def create_translation_engine(engine_name: str = "google", **kwargs) -> TranslationEngine:
    """Factory function to create a translation engine by name.

    Args:
        engine_name: Engine identifier ("google", "argos", "llm", "claude").
        **kwargs: Additional keyword arguments passed to the engine constructor
            (e.g. model, base_url for LLM engines).
    """
    engines: dict[str, type[TranslationEngine]] = {
        "google": GoogleTranslationEngine,
        "argos": ArgosTranslationEngine,
        "llm": LLMTranslationEngine,
        "claude": ClaudeTranslationEngine,
    }
    if engine_name not in engines:
        raise ValueError(f"Unknown translation engine: {engine_name!r}. Choose from: {list(engines)}")
    return engines[engine_name](**kwargs)


def translate_srt(
    subtitles: list[srt_lib.Subtitle],
    engine: TranslationEngine,
    batch_size: int = 20,
    context_lines: int = 0,
) -> list[srt_lib.Subtitle]:
    """Translate a list of SRT subtitles.

    Args:
        subtitles: Parsed SRT subtitle objects.
        engine: Translation engine to use.
        batch_size: Number of subtitles to translate per batch.
        context_lines: Number of preceding translated subtitle pairs to pass
            as context to the engine (useful for LLM engines).

    Returns:
        New list of subtitles with translated content.
    """
    from tqdm import tqdm

    translated = []
    history: list[tuple[str, str]] = []

    for i in tqdm(range(0, len(subtitles), batch_size), desc="Translating"):
        batch = subtitles[i : i + batch_size]
        texts = [sub.content for sub in batch]

        context = history[-context_lines:] if context_lines > 0 else None
        translations = engine.translate_batch(texts, context=context)

        for sub, trans in zip(batch, translations):
            translated.append(srt_lib.Subtitle(
                index=sub.index,
                start=sub.start,
                end=sub.end,
                content=trans,
            ))
            history.append((sub.content, trans))

    return translated
