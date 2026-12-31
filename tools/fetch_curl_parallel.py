#!/usr/bin/env python3
"""Parallel HTTP Range downloader using curl.exe child processes.

Fallback for hosts where Python requests stalls. Writes the same
<out>.parts/part_XXXXX files as fetch_lfs_parallel.py; afterwards run
fetch_lfs_parallel.py with the same --out/--size/--chunk-mb to verify,
assemble and hash (completed parts are skipped).
"""
import argparse, concurrent.futures as cf, os, shutil, subprocess, sys, threading, time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--chunk-mb", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--max-time", type=int, default=2400)
    args = ap.parse_args()
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if not curl:
        print("curl not found", file=sys.stderr); return 2
    out = Path(args.out); parts = out.with_suffix(out.suffix + ".parts"); parts.mkdir(parents=True, exist_ok=True)
    chunk = int(args.chunk_mb * 1024 * 1024)
    tasks = []
    i = 0
    for start in range(0, args.size, chunk):
        tasks.append((i, start, min(start + chunk - 1, args.size - 1)))
        i += 1
    lock = threading.Lock(); done = 0; done_bytes = 0; t0 = time.time()

    def fetch(item):
        nonlocal done, done_bytes
        idx, start, end = item
        expected = end - start + 1
        part = parts / f"part_{idx:05d}"
        if part.exists() and part.stat().st_size == expected:
            with lock:
                done += 1; done_bytes += expected
            return True
        for attempt in range(1, args.retries + 1):
            if part.exists():
                try: part.unlink()
                except OSError: pass
            # Keep flags minimal: extra --retry/--speed-limit combinations caused
            # zero-byte stalls with the ATLAS endpoint on 2027-01-01.
            cmd = [curl, "-sS", "-L", "--max-time", str(args.max_time),
                   "-r", f"{start}-{end}", "-o", str(part), args.url]
            try:
                r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=args.max_time + 120)
                ok = r.returncode == 0 and part.exists() and part.stat().st_size == expected
            except subprocess.TimeoutExpired:
                ok = False
                try: part.unlink()
                except OSError: pass
            if ok:
                with lock:
                    done += 1; done_bytes += expected
                    if done % 5 == 0 or done == len(tasks):
                        el = max(time.time() - t0, 1e-6)
                        print(f"{done}/{len(tasks)} parts {done_bytes/1e6:.1f}/{args.size/1e6:.1f} MB avg {done_bytes/1e6/el:.3f} MB/s elapsed {el:.0f}s", flush=True)
                return True
            time.sleep(min(2 * attempt, 12))
        raise RuntimeError(f"part {idx} failed after {args.retries} attempts")

    print(f"curl parallel: {args.size} bytes, {len(tasks)} parts, {args.workers} workers", flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch, t) for t in tasks]
        for f in cf.as_completed(futs):
            f.result()
    print("all parts complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
