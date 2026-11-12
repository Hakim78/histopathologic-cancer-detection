# Windows: `coral extract` crashes with `OSError: [WinError 87]` whenever a same-host `.lock` file exists (stale locks can never be reclaimed)

## Environment

- CORAL commit `a73af75ce3adcbbfe6601ae1399ce4cd958a0cb3`, editable install with `uv` (base extras only)
- Python 3.12.11 (python.org build), Windows 11 (10.0.26200)

## Reproduction

```bash
coral ingest --image-dir synth_cohort --job-dir job --mpp 0.5 --nuclear-marker DAPI
coral tissue --job-dir job --segmentation-method otsu
coral patch --job-dir job --patch-size 64 --mode grid
# a lock left by a crashed run: same hostname, pid that no longer exists
python -c "import json,socket; open('job/slide02.zarr.lock','w').write(json.dumps({'pid': 999999, 'hostname': socket.gethostname(), 'created_at': 0}))"
coral extract --job-dir job --extractor mean_marker --device cpu
```

Observed: full traceback, exit code 1, no slide processed.

```
│ > 308 │   │   stale = locks.clear_locks(job_dir, stale_only=True)
│ C:\...\src\coral\utils\locks.py:209 in clear_locks
│ > 209 │   │   drop = not stale_only or _is_stale_lock_file(
│ C:\...\src\coral\utils\locks.py:143 in _is_stale_lock_file
│ C:\...\src\coral\utils\locks.py:118 in _pid_is_running
OSError: [WinError 87] Paramètre incorrect
```

Direct check of the primitive on this platform:

```
>>> os.kill(999999, 0)
OSError: [WinError 87] Paramètre incorrect
```

## Expected

The stale lock is reclaimed ("Reclaimed 1 stale lock(s) from a previous run.") and extraction proceeds, as on Linux and macOS.

## Cause

`src/coral/utils/locks.py`, `_pid_is_running` (lines 109 to 122): `os.kill(pid, 0)` is wrapped for `ProcessLookupError` and `PermissionError` only. On Windows, CPython maps a missing pid to `OSError` with `winerror == 87` (EINVAL), which escapes the function, escapes `_is_stale_lock_file`, and takes `clear_locks` down with it. Because `clear_locks` runs at the start of every `coral extract`, one leftover lock from a crashed run (exactly the case the stale-lock logic exists for) makes every later `coral extract` on that job dir crash until the file is deleted by hand.

Note: on this Python build `os.kill(pid, 0)` on a *live* pid neither raises nor terminates the process (checked with a child `sleep` process), so the fix only needs the missing branch.

## Fix

`coral_patches/0001-locks-treat-WinError-87-from-os.kill-as-a-dead-pid-o.patch`: add an `except OSError` branch that returns `False` for `winerror == 87` and keeps the lock (returns `True`) for any other unexpected error. Verified on Windows: with the patch, the same reproduction prints the reclaim message, extracts both slides and removes the lock.
