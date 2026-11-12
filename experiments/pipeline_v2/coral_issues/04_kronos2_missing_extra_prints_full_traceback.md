# `coral extract --extractor KRONOS2` without the `kronos2` extra prints a full Rich traceback before the one-line hint

## Environment

- CORAL commit `a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3`, editable install with `uv` (base extras only)
- Python 3.12.11, Windows 11

## Reproduction

```bash
coral extract --job-dir job --extractor KRONOS2 --device cpu
```

Observed: after the usual header, a multi-screen Rich traceback ending with

```
ImportError: KRONOS2 needs the optional `kronos2` extra (torch + transformers +
xformers + timm) — install it: `uv sync --extra kronos2` (or `pip install
coral[kronos2]`).
```

The message itself is exactly right; the traceback above it (dozens of frames through `coral.features.kronos2`, the Triton-probe comment block, Typer internals) hides it and reads as a crash.

## Expected

The same one-line hint, logged at ERROR level with exit code 1, without the traceback, the way `resolve_device` errors are already handled in `src/coral/cli/extract.py` (`except CoralError as exc: logger.error(...); raise typer.Exit(code=1)`).

## Probable cause

`extractor_cls.build(device=device)` (`src/coral/cli/extract.py`, around line 271) is not wrapped: the `ImportError` raised by the KRONOS2 module propagates to Typer, which renders it with its Rich traceback.

## Suggested fix

Catch `ImportError` around the extractor build, log `str(exc)` and exit 1. Two or three lines; no behaviour change when the extra is installed.
