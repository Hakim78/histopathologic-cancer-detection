# `coral extract --device cuda:0` aborts on a torch-less base install even for the numpy-only `mean_marker` extractor, while the README promises automatic CPU fallback

## Environment

- CORAL commit `a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3`, editable install with `uv` (base extras only: no torch)
- Python 3.12.11, Windows 11, no GPU

## What the README says

"If something isn't supported on the selected device, CORAL falls back to CPU automatically." and "the mean_marker encoder works out of the box" (base install, no torch extra).

## Reproduction

```bash
coral ingest --image-dir synth_cohort --job-dir job --mpp 0.5 --nuclear-marker DAPI
coral tissue --job-dir job --segmentation-method otsu
coral patch --job-dir job --patch-size 64 --mode grid
coral extract --job-dir job --extractor mean_marker --device cuda:0
```

Observed (exit code 1, nothing extracted):

```
ERROR    --device 'cuda:0' requested but torch is not installed; install a
         torch-backed extra (e.g. `uv sync --extra kronos2`).
```

`--device cpu` and the default (`auto`) work and produce `features/0.5mpp_64px/mean_marker/markers_all` of shape (144, 4).

## Expected

For an extractor that never touches torch, an unavailable device should degrade to CPU with a warning (as documented), instead of asking the user to install a torch extra that `mean_marker` does not need. For torch-backed extractors the current error is appropriate.

## Probable cause

`src/coral/cli/extract.py` resolves the device before it knows the extractor (`resolve_device(spec)` around line 233), and `coral.utils.device.resolve_device` raises `CoralError` for any non-CPU spec when `import torch` fails. The extractor is only built afterwards (`extractor_cls.build(device=device)`, line 271).

A minimal fix is proposed in `coral_patches/0002-extract-fall-back-to-cpu-for-numpy-only-extractors-w.patch` (warn and use CPU when torch is missing and the extractor is `mean_marker`).
