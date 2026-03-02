# srt-extractor

CLI tool that extracts burned-in (hardcoded) Chinese subtitles from video files using OCR and generates `.srt` subtitle files. Optionally translates them to English.

## How it works

1. Samples video frames at a configurable rate (default 2 fps)
2. Crops the scan region (default: bottom 20% of frame)
3. Skips blank frames with no text
4. Runs OCR on each frame using RapidOCR (PaddleOCR models via ONNX)
5. Tracks each text detection across frames by bounding-box overlap — text that stays in the same position is merged into a single SRT entry
6. When text disappears, the entry is finalized with its start/end timestamps
7. Multiple simultaneous text regions (subtitles, signs, titles) are tracked independently and interleaved by start time in the output
8. Optionally translates via Google Translate, Argos (offline), or LLM APIs (OpenAI, Claude, DeepSeek, etc.)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

For offline translation support:

```bash
pip install -e ".[argos]"
```

For LLM-powered translation (OpenAI, DeepSeek, Ollama, etc.):

```bash
pip install -e ".[llm]"
```

For Claude-powered translation:

```bash
pip install -e ".[claude]"
```

## Usage

### Extract Chinese subtitles from a video

```bash
srt-extractor extract video.mp4 -o chinese.srt
```

### Capture all on-screen text (subtitles + signs + titles)

Widen the crop region to scan the full frame:

```bash
srt-extractor extract video.mp4 -o chinese.srt --crop-top 0.0 --crop-bottom 1.0
```

Each piece of text is tracked by its screen position. A subtitle at the bottom and a sign in the middle are tracked as separate entries, interleaved in the SRT by start time.

### Translate an existing SRT file to English

```bash
srt-extractor translate chinese.srt -o english.srt
```

### Translate with LLM engines

LLM engines use a sliding context window of preceding subtitles for significantly better translation quality (consistent names, pronouns, tone).

```bash
# OpenAI (requires OPENAI_API_KEY env var)
srt-extractor translate chinese.srt -o english.srt --engine llm

# DeepSeek (cheap, good at Chinese)
srt-extractor translate chinese.srt -o english.srt --engine llm \
  --model deepseek-chat --base-url https://api.deepseek.com

# Claude (requires ANTHROPIC_API_KEY env var)
srt-extractor translate chinese.srt -o english.srt --engine claude

# Disable context window (faster/cheaper, per-line translation)
srt-extractor translate chinese.srt -o english.srt --engine llm --context-lines 0
```

### Extract and translate in one step

```bash
srt-extractor full video.mp4 -o english.srt --chinese-srt chinese.srt
```

The `--chinese-srt` flag saves the intermediate Chinese subtitles. Without it, only the translated output is kept.

## Options

### extract

| Flag | Default | Description |
|------|---------|-------------|
| `--fps` | `2` | Frames per second to sample |
| `--crop-top` | `0.80` | Top of scan region (fraction of frame height) |
| `--crop-bottom` | `1.0` | Bottom of scan region |
| `--confidence` | `0.3` | Minimum OCR confidence threshold |
| `--similarity` | `0.50` | Text similarity threshold for tracking across frames |
| `--ocr-engine` | `rapidocr` | OCR engine (`rapidocr` or `easyocr`) |
| `-v, --verbose` | off | Print per-frame OCR results |

### translate

| Flag | Default | Description |
|------|---------|-------------|
| `--engine` | `google` | Translation engine (`google`, `argos`, `llm`, or `claude`) |
| `--batch-size` | `20` | Subtitles per translation batch |
| `--model` | varies | LLM model name (e.g. `gpt-4o-mini`, `deepseek-chat`, `claude-sonnet-4-6`) |
| `--base-url` | — | API base URL for OpenAI-compatible engines |
| `--context-lines` | `10` | Number of preceding subtitles to include as context for LLM engines |

### full

Accepts all flags from both `extract` and `translate`.

## Tips

- **Subtitles not in the bottom 20%?** Adjust `--crop-top` and `--crop-bottom`. For example, `--crop-top 0.0 --crop-bottom 0.15` targets the top 15% of the frame.
- **Capture everything on screen?** Use `--crop-top 0.0 --crop-bottom 1.0` to scan the full frame.
- **Too much noise?** Raise `--confidence` (e.g. `0.5`) to discard low-quality OCR results.
- **Text tracked as separate entries when it shouldn't be?** Lower `--similarity` (e.g. `0.3`) so OCR variations across frames still match.
- **Slow processing?** Lower `--fps` to `1` to sample fewer frames. `2` is usually sufficient for subtitles that stay on screen for 1+ seconds.

## Dependencies

- [RapidOCR](https://github.com/RapidAI/RapidOCR) — Chinese OCR via PaddleOCR ONNX models
- [OpenCV](https://opencv.org/) — video frame reading
- [srt](https://pypi.org/project/srt/) — SRT file parsing/writing
- [deep-translator](https://pypi.org/project/deep-translator/) — Google Translate backend
- [argostranslate](https://github.com/argosopentech/argos-translate) — offline translation (optional)
- [openai](https://pypi.org/project/openai/) — OpenAI/DeepSeek/Ollama LLM translation (optional)
- [anthropic](https://pypi.org/project/anthropic/) — Claude LLM translation (optional)
