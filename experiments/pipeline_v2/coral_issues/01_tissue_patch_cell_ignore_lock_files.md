# `coral tissue`, `coral patch` and `coral cell` ignore `.lock` files; only `coral extract` honours them

## Environment

- CORAL commit `a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3` (main, 2026-08-27), editable install with `uv` (base extras only)
- Python 3.12.11, Windows 11 (10.0.26200), uv 0.8.12
- Synthetic cohort: two slides, four uint16 channel TIFFs each (768 x 768), ingested with `--mpp 0.5 --nuclear-marker DAPI`

## What the README says

"Smart resume: outputs are tracked per-slide; re-running on the same `--job-dir` skips already-completed work, and `.lock` files protect in-flight tasks."

## Reproduction

```bash
coral ingest --image-dir synth_cohort --job-dir job --mpp 0.5 --nuclear-marker DAPI
# simulate another live run holding slide02 (pid of a live process on this host)
python -c "import json,os,socket,time; open('job/slide02.zarr.lock','w').write(json.dumps({'pid': os.getppid(), 'hostname': socket.gethostname(), 'created_at': time.time()}))"
coral tissue --job-dir job --segmentation-method otsu
coral patch  --job-dir job --patch-size 64 --mode grid
```

Observed: both commands process `slide02.zarr` as if no lock existed:

```
[2/2] slide02.zarr
slide02: 41.7% tissue · 1 polygon(s) · saved tissue overlay · 4.2s
...
slide02: 144 patches (80 with tissue) · saved patch overlay · 0.012s
```

The lock file is left untouched afterwards. `coral extract` on the same job dir does consult the lock (it goes through `locks.clear_locks` and the locked cohort loop).

## Expected

Either every stage that writes into a store skips a slide whose `.lock` is live (and reclaims a stale one), as the README states, or the README scopes the guarantee to `coral extract` (and `coral cell` if it applies).

## Probable cause

`src/coral/cli/tissue.py`, `patch.py`, `cell.py` and `ingest.py` contain no call to `coral.utils.locks` nor to the locked cohort loop of `src/coral/processor.py`; only `src/coral/cli/extract.py` does (`clear_locks` at line 308, then the processor loop that calls `is_locked` / `is_stale_lock` / `create_lock` / `remove_lock`).

## Impact

Two operators (or a scheduler retry) running `coral tissue` or `coral patch` on the same `--job-dir` can write the same store concurrently; the Zarr arrays and `state.json` may end up interleaved. Low likelihood in single-user use, but it contradicts the documented guarantee.
