# srt-extractor

CLI tool that extracts burned-in (hardcoded) Chinese subtitles from video files using OCR and generates `.srt` subtitle files. Optionally translates them to English.

## How it works

1. Samples video frames at a configurable rate (default 2 fps)
2. Crops the subtitle region (default: bottom 20% of frame)
3. Skips blank frames with no text
4. Runs OCR on each frame using RapidOCR (PaddleOCR models via ONNX)
5. Deduplicates consecutive identical/similar results
6. Outputs a properly timestamped `.srt` file
7. Optionally translates via Google Translate or Argos (offline)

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

## Usage

### Extract Chinese subtitles from a video

```bash
srt-extractor extract video.mp4 -o chinese.srt
```

### Translate an existing SRT file to English

```bash
srt-extractor translate chinese.srt -o english.srt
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
| `--crop-top` | `0.80` | Top of subtitle region (fraction of frame height) |
| `--crop-bottom` | `1.0` | Bottom of subtitle region |
| `--confidence` | `0.3` | Minimum OCR confidence threshold |
| `--similarity` | `0.85` | Dedup threshold for merging consecutive results |
| `--ocr-engine` | `rapidocr` | OCR engine (`rapidocr` or `easyocr`) |
| `-v, --verbose` | off | Print per-frame OCR results |

### translate

| Flag | Default | Description |
|------|---------|-------------|
| `--engine` | `google` | Translation engine (`google` or `argos`) |
| `--batch-size` | `20` | Subtitles per translation batch |

### full

Accepts all flags from both `extract` and `translate`.

## Tips

- **Subtitles not in the bottom 20%?** Adjust `--crop-top` and `--crop-bottom`. For example, `--crop-top 0.0 --crop-bottom 0.15` targets the top 15% of the frame.
- **Too much noise?** Raise `--confidence` (e.g. `0.5`) to discard low-quality OCR results.
- **Duplicate subtitles?** Lower `--similarity` (e.g. `0.7`) for more aggressive merging.
- **Slow processing?** Lower `--fps` to `1` to sample fewer frames. `2` is usually sufficient for subtitles that stay on screen for 1+ seconds.

## Dependencies

- [RapidOCR](https://github.com/RapidAI/RapidOCR) — Chinese OCR via PaddleOCR ONNX models
- [OpenCV](https://opencv.org/) — video frame reading
- [srt](https://pypi.org/project/srt/) — SRT file parsing/writing
- [deep-translator](https://pypi.org/project/deep-translator/) — Google Translate backend
- [argostranslate](https://github.com/argosopentech/argos-translate) — offline translation (optional)
