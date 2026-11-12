# `coral ingest` prints "✅ Done!" and "👉 No manual review needed. Continue to your next step" even when some images failed, then exits 1

## Environment

- CORAL commit `a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3`, editable install with `uv`
- Python 3.12.11, Windows 11

## Reproduction

```bash
mkdir cohort_bad && cp -r synth_cohort/slide01 cohort_bad/ && mkdir cohort_bad/slide_vide && echo x > cohort_bad/notes.txt
coral ingest --image-dir cohort_bad --job-dir job_bad --mpp 0.5 --nuclear-marker DAPI
```

Observed (exit code 1):

```
INFO     [1/2] slide01 ingested
ERROR    [2/2] slide_vide FAILED
ERROR      No TIFF files found in cohort_bad\slide_vide (looked for extensions: ['.tif', '.tiff']).
INFO     ✅ Done! Ingested 1/2 image(s) in 0.282s
INFO     Check progress: coral status --job-dir job_bad
INFO     👉 No manual review needed. Continue to your next step (tissue/cell/patch/extract).
ERROR    1 image(s) failed
```

The per-image error and the final "1 image(s) failed" are correct (the non-image `notes.txt` is silently skipped, as documented). The two celebratory lines in between are misleading in a log read after the fact: a reader sees "Done!" and "Continue" before the failure count.

## Expected

Either print the failure count before the next-step hint, or word the hint conditionally ("1 of 2 images ingested; 1 failed, see above. Continue with the ingested images or fix and re-run ingest").

## Probable cause

`src/coral/cli/ingest.py`, lines 484 to 508: the `if n_ok:` block logs the banner and calls `_review_next_steps(...)` before the `if failures:` block logs the count and exits.
